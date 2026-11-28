use std::collections::HashMap;
use std::sync::{Arc, Mutex, mpsc as std_mpsc};
use std::thread::{self, JoinHandle};

use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::Request as HttpRequest;
use hyper_util::client::legacy::Client;
use hyper_util::client::legacy::connect::HttpConnector;
use sm80_runtime::{EventHeader, SubmissionId, WorkerCommand, WorkerEvent, WorkerIo};
use tokio::runtime::Handle;
use tokio::sync::oneshot;
use tokio::task::JoinHandle as TaskHandle;

use crate::{BoxError, PendingRequest, PendingRequests, Upstream};

pub type HttpClient = Client<HttpConnector, Full<Bytes>>;
type ActiveTasks = Arc<Mutex<HashMap<SubmissionId, (EventHeader, TaskHandle<()>)>>>;

pub fn spawn(
    io: WorkerIo,
    pending: PendingRequests,
    upstream: Arc<Upstream>,
    client: HttpClient,
    runtime: Handle,
    wake: std_mpsc::Sender<()>,
) -> JoinHandle<()> {
    thread::spawn(move || {
        let _wake_on_exit = WakeOnExit(wake.clone());
        let io = io;
        let active: ActiveTasks = Arc::new(Mutex::new(HashMap::new()));
        while let Ok(command) = io.commands.recv() {
            match command {
                WorkerCommand::Submit(submission) => {
                    let id = submission.submission_id;
                    let header = EventHeader::new(&submission);
                    let Some(prepared) = pending
                        .lock()
                        .expect("pending request mutex poisoned")
                        .remove(&submission.request.id)
                    else {
                        send(
                            &io.events,
                            &wake,
                            WorkerEvent::Failed {
                                header,
                                error: "missing prepared upstream request".to_owned(),
                            },
                        );
                        continue;
                    };
                    let events = io.events.clone();
                    let client = client.clone();
                    let upstream = Arc::clone(&upstream);
                    let tasks = Arc::clone(&active);
                    let wake = wake.clone();
                    let (start_tx, start_rx) = oneshot::channel();
                    let task = runtime.spawn(async move {
                        if start_rx.await.is_ok() {
                            run_submission(header, prepared, upstream, client, events, wake).await;
                        }
                        tasks
                            .lock()
                            .expect("active upstream mutex poisoned")
                            .remove(&id);
                    });
                    active
                        .lock()
                        .expect("active upstream mutex poisoned")
                        .insert(id, (header, task));
                    let _ = start_tx.send(());
                }
                WorkerCommand::Cancel { submission_id } => {
                    let active = active
                        .lock()
                        .expect("active upstream mutex poisoned")
                        .remove(&submission_id);
                    if let Some((header, task)) = active {
                        let events = io.events.clone();
                        let wake = wake.clone();
                        runtime.spawn(async move {
                            task.abort();
                            let _ = task.await;
                            send(
                                &events,
                                &wake,
                                WorkerEvent::CancellationAcknowledged(header),
                            );
                        });
                    }
                }
            }
        }
    })
}

struct WakeOnExit(std_mpsc::Sender<()>);

impl Drop for WakeOnExit {
    fn drop(&mut self) {
        let _ = self.0.send(());
    }
}

async fn run_submission(
    header: EventHeader,
    prepared: PendingRequest,
    upstream: Arc<Upstream>,
    client: HttpClient,
    events: std_mpsc::Sender<WorkerEvent>,
    wake: std_mpsc::Sender<()>,
) {
    if let Err(error) = forward(header, prepared, &upstream, &client, &events, &wake).await {
        send(
            &events,
            &wake,
            WorkerEvent::Failed {
                header,
                error: error.to_string(),
            },
        );
    }
}

async fn forward(
    header: EventHeader,
    prepared: PendingRequest,
    upstream: &Upstream,
    client: &HttpClient,
    events: &std_mpsc::Sender<WorkerEvent>,
    wake: &std_mpsc::Sender<()>,
) -> Result<(), BoxError> {
    let request = HttpRequest::post(upstream.chat_uri()?)
        .header(hyper::header::CONTENT_TYPE, "application/json")
        .body(Full::new(prepared.body))?;
    let response = client.request(request).await?;
    if !response.status().is_success() {
        let status = response.status();
        if status.is_client_error() {
            // The upstream's own 4xx (its 400 validation body, a 429
            // shed with Retry-After) is the client's answer, not a
            // gateway failure: pass it through unchanged.
            let retry_after = response
                .headers()
                .get(hyper::header::RETRY_AFTER)
                .and_then(|value| value.to_str().ok())
                .map(str::to_owned);
            let body = response.into_body().collect().await?.to_bytes();
            send(
                events,
                wake,
                WorkerEvent::UpstreamError {
                    header,
                    status: status.as_u16(),
                    body: String::from_utf8_lossy(&body).into_owned(),
                    retry_after,
                },
            );
            return Ok(());
        }
        return Err(format!("upstream returned HTTP {status}").into());
    }
    send(events, wake, WorkerEvent::Started(header));

    let mut body = response.into_body();
    let mut pending_utf8 = Vec::new();
    while let Some(frame) = body.frame().await {
        let frame = frame?;
        if let Ok(data) = frame.into_data()
            && let Some(text) = decode_utf8_frame(&mut pending_utf8, &data)?
        {
            send(events, wake, WorkerEvent::Token { header, text });
        }
    }
    if !pending_utf8.is_empty() {
        return Err("upstream response was not UTF-8".into());
    }
    send(events, wake, WorkerEvent::Completed(header));
    Ok(())
}

/// Decodes one HTTP data frame while carrying any incomplete trailing UTF-8
/// sequence across frame boundaries so multi-byte characters split across
/// frames are forwarded intact instead of rejected as invalid UTF-8.
pub(crate) fn decode_utf8_frame(
    pending: &mut Vec<u8>,
    data: &[u8],
) -> Result<Option<String>, &'static str> {
    if data.is_empty() {
        return Ok(None);
    }
    if pending.is_empty() {
        match std::str::from_utf8(data) {
            Ok(valid) => Ok(Some(valid.to_owned())),
            Err(error) => {
                if error.error_len().is_some() {
                    return Err("upstream response was not UTF-8");
                }
                let valid_up_to = error.valid_up_to();
                pending.extend_from_slice(&data[valid_up_to..]);
                if valid_up_to > 0 {
                    let valid = std::str::from_utf8(&data[..valid_up_to])
                        .expect("prefix validated by from_utf8");
                    Ok(Some(valid.to_owned()))
                } else {
                    Ok(None)
                }
            }
        }
    } else {
        pending.extend_from_slice(data);
        match std::str::from_utf8(pending) {
            Ok(valid) => {
                let text = valid.to_owned();
                pending.clear();
                Ok(Some(text))
            }
            Err(error) => {
                if error.error_len().is_some() {
                    return Err("upstream response was not UTF-8");
                }
                let valid_up_to = error.valid_up_to();
                if valid_up_to > 0 {
                    let text = std::str::from_utf8(&pending[..valid_up_to])
                        .expect("prefix validated by from_utf8")
                        .to_owned();
                    pending.drain(..valid_up_to);
                    Ok(Some(text))
                } else {
                    Ok(None)
                }
            }
        }
    }
}

fn send(events: &std_mpsc::Sender<WorkerEvent>, wake: &std_mpsc::Sender<()>, event: WorkerEvent) {
    if events.send(event).is_ok() {
        let _ = wake.send(());
    }
}
