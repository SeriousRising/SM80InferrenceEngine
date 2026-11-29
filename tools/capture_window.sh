#!/bin/bash
# capture_window.sh [MINUTES]: run on the DESKTOP during a GPU window Cody approved. Holds the shared ds41-vm131
# lock with an rw-* unit (keep-serving skips while one is active), stops Maya, runs the vLLM capture on VM131
# (VARIANT, default experiments/vllm/capture-layer0.json = layers 0-3; experiments/vllm/capture-rank0.json = layers
# 0-23 with light layers 4-23), copies it back to .local/captures/$CAPTURE_NAME-<time>, lists it with
# inspect_capture.py, and always restores and verifies Maya on exit after Maya has been stopped.
set -euo pipefail
cd "$(dirname "$0")/.."

MINUTES=${1:-40}
UNIT=rw-sm80-capture
LOCK=${LOCK:-$HOME/.local/state/ds41-vm131.lock}
LOCK_POLL_ATTEMPTS=${LOCK_POLL_ATTEMPTS:-120}
LOCK_POLL_SLEEP=${LOCK_POLL_SLEEP:-5}
D=/mnt/cmpmodel/ds41
VARIANT=${VARIANT:-experiments/vllm/capture-layer0.json}
OUT=.local/captures/${CAPTURE_NAME:-layers0-3}-$(date -u +%Y%m%dT%H%M%SZ)

if [[ ! "$MINUTES" =~ ^[1-9][0-9]*$ ]]; then
  echo "Invalid MINUTES: '$MINUTES' (expected positive integer)" >&2
  exit 1
fi
if [[ ! "$LOCK_POLL_ATTEMPTS" =~ ^[1-9][0-9]*$ ]]; then
  echo "Invalid LOCK_POLL_ATTEMPTS: '$LOCK_POLL_ATTEMPTS' (expected positive integer)" >&2
  exit 1
fi
if [[ ! "$LOCK_POLL_SLEEP" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
  echo "Invalid LOCK_POLL_SLEEP: '$LOCK_POLL_SLEEP' (expected non-negative number)" >&2
  exit 1
fi

resolve_capture_container() {
  local variant_path=$1
  if [ ! -f "$variant_path" ]; then
    echo "Capture variant not found: $variant_path" >&2
    return 1
  fi
  python3 -c 'import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    data = json.load(f)
name = data.get("name")
if not isinstance(name, str) or not name:
    raise SystemExit("missing variant name")
print("sm80-qwen-" + name)' "$variant_path"
}

RESOLVED_CONTAINER=$(resolve_capture_container "$VARIANT")
if [[ ! "$RESOLVED_CONTAINER" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]]; then
  echo "Invalid CAPTURE_CONTAINER: '$RESOLVED_CONTAINER'" >&2
  exit 1
fi
if [ "${CAPTURE_CONTAINER+set}" = set ] && [ "$CAPTURE_CONTAINER" != "$RESOLVED_CONTAINER" ]; then
  echo "CAPTURE_CONTAINER '$CAPTURE_CONTAINER' does not match variant container '$RESOLVED_CONTAINER'" >&2
  exit 1
fi
CAPTURE_CONTAINER=$RESOLVED_CONTAINER

SSH_BIN=${SSH_BIN:-$(command -v ssh || echo /usr/bin/ssh)}

sd_quote() {
  local s=$1
  s=${s//\\/\\\\}
  s=${s//\"/\\\"}
  printf '"%s"' "$s"
}

UNIT_STARTED=0
LOCK_HELD=0
MAYA_STOPPED=0
CID_FILE=
CHILD_PID=
CLEANUP_STARTED=0

lock_is_held() {
  local main_pid
  main_pid=$(systemctl --user show -p MainPID --value "$UNIT" 2>/dev/null || true)
  [[ "$main_pid" =~ ^[1-9][0-9]*$ ]] || return 1
  pgrep -P "$main_pid" >/dev/null 2>&1
}

stop_recorded_container() {
  local cid
  [ -n "${CID_FILE:-}" ] && [ -f "$CID_FILE" ] || return 0
  cid=$(tr -d '[:space:]' < "$CID_FILE" 2>/dev/null || true)
  if [[ ! "$cid" =~ ^[a-f0-9]{12,64}$ ]]; then
    return 0
  fi
  echo "== stopping capture container $CAPTURE_CONTAINER ($cid) $(date -u +%T)"
  if "$SSH_BIN" vm131 "sudo docker stop -t 60 '$cid' >/dev/null 2>&1 || [ \"\$(sudo docker inspect -f '{{.State.Running}}' '$cid' 2>/dev/null || echo false)\" != true ]"; then
    : > "$CID_FILE"
  else
    echo "WARNING: failed to stop capture container $CAPTURE_CONTAINER ($cid); preserving $CID_FILE" >&2
    return 1
  fi
}

restore_maya() {
  local rc=$?
  local restore_rc=0
  if [ "$CLEANUP_STARTED" -eq 1 ]; then
    return "$rc"
  fi
  CLEANUP_STARTED=1
  set +e
  if [ -n "${CHILD_PID:-}" ]; then
    kill "$CHILD_PID" 2>/dev/null || true
    wait "$CHILD_PID" 2>/dev/null || true
    CHILD_PID=
  fi
  stop_recorded_container || true
  if [ "$UNIT_STARTED" -eq 1 ]; then
    systemctl --user stop "$UNIT" 2>/dev/null
  fi
  if [ -n "${CID_FILE:-}" ] && [ -s "$CID_FILE" ]; then
    echo "WARNING: capture container may still be running; preserving $CID_FILE" >&2
    restore_rc=1
  elif [ -n "${CID_FILE:-}" ]; then
    rm -f "$CID_FILE" "${CID_FILE}.tmp"
  fi
  if [ "$LOCK_HELD" -eq 1 ] && [ "$MAYA_STOPPED" -eq 1 ]; then
    echo "== restoring Maya $(date -u +%T)"
    # The same command keep-serving runs, under the same lock, so the two can never race.
    if ! getsecret llm/cmp170hx | flock "$LOCK" "$SSH_BIN" vm131 "IFS= read -r K; export STRATA_API_KEY=\"\$K\"; \
      curl -sf -m 5 127.0.0.1:8080/health >/dev/null && exit 0; bash $D/serve.sh stop >/dev/null; \
      cp $D/strata/data/dsv41/profile-blend.bin $D/models/GSQ-RCO/IQ2_XXS/maya-pack/expert-profile.bin; \
      bash $D/serve.sh start $D/maya-gsq-spy2y.json maya lan && for i in \$(seq 1 360); do \
      curl -sf -m 5 127.0.0.1:8080/health >/dev/null && echo MAYA_UP && exit 0; sleep 5; done; exit 1"; then
      echo "ERROR: failed to restore Maya on VM131" >&2
      restore_rc=1
    elif ! getsecret llm/cmp170hx | "$SSH_BIN" vm131 'IFS= read -r K; nvidia-smi --query-compute-apps=process_name --format=csv,noheader | sort | uniq -c;
      curl -s -m 180 -H "Authorization: Bearer $K" -H "Content-Type: application/json" 127.0.0.1:8080/v1/chat/completions \
      -d "{\"model\":\"deepseek-v4.1-flash\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17*23? Reply with only the number.\"}],\"max_tokens\":512,\"reasoning_effort\":\"low\"}" \
      | python3 -c "import json,sys; print(\"maya check:\", json.load(sys.stdin)[\"choices\"][0][\"message\"].get(\"content\"))"'; then
      echo "ERROR: Maya post-restore health smoke failed on VM131" >&2
      restore_rc=1
    fi
  fi
  if [ "$rc" -eq 0 ] && [ "$restore_rc" -ne 0 ]; then
    exit "$restore_rc"
  fi
  return "$rc"
}

if systemctl --user is-active --quiet "$UNIT"; then
  echo "$UNIT already active" >&2
  exit 1
fi

trap restore_maya EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

CID_FILE=$(mktemp "${TMPDIR:-/tmp}/sm80-capture-cid.XXXXXX")
EXEC_STOP_POST_SCRIPT='cid=$(tr -d "[:space:]" < "$1" 2>/dev/null || true); if [[ "$cid" =~ ^[a-f0-9]{12,64}$ ]]; then if "$2" vm131 "sudo docker stop -t 60 '\''$cid'\'' >/dev/null 2>&1 || [ \"\$(sudo docker inspect -f '\''{{.State.Running}}'\'' '\''$cid'\'' 2>/dev/null || echo false)\" != true ]"; then rm -f "$1"; fi; fi'
EXEC_STOP_POST_PROP="ExecStopPost=:/bin/bash -c $(sd_quote "$EXEC_STOP_POST_SCRIPT") _ $(sd_quote "$CID_FILE") $(sd_quote "$SSH_BIN")"

systemd-run --user --unit="$UNIT" --description="SM80 layer-0 capture window ($MINUTES min)" \
  -p "$EXEC_STOP_POST_PROP" \
  flock "$LOCK" sleep $(( MINUTES * 60 )) >/dev/null
UNIT_STARTED=1

for (( i = 1; i <= LOCK_POLL_ATTEMPTS; i++ )); do
  if systemctl --user is-failed --quiet "$UNIT"; then
    echo "Transient lock unit $UNIT failed while waiting for $LOCK" >&2
    exit 2
  fi
  unit_state=$(systemctl --user is-active "$UNIT" 2>/dev/null || true)
  case "$unit_state" in
    active)
      if lock_is_held; then
        LOCK_HELD=1
        break
      fi
      ;;
    activating)
      ;;
    *)
      echo "Transient lock unit $UNIT stopped unexpectedly (state: ${unit_state:-unknown}) while waiting for $LOCK" >&2
      exit 2
      ;;
  esac
  if [ "$i" -lt "$LOCK_POLL_ATTEMPTS" ] && [ "$LOCK_POLL_SLEEP" != "0" ]; then
    sleep "$LOCK_POLL_SLEEP" &
    CHILD_PID=$!
    wait "$CHILD_PID" || true
    CHILD_PID=
  fi
done

if [ "$LOCK_HELD" -ne 1 ]; then
  echo "Timed out waiting for $UNIT to acquire $LOCK after $LOCK_POLL_ATTEMPTS attempts" >&2
  exit 2
fi

echo "== window held $(date -u +%T); stopping Maya"
MAYA_STOPPED=1
"$SSH_BIN" vm131 "bash $D/serve.sh stop"
tools/sync_vm131.sh

printf -v VARIANT_Q '%q' "$VARIANT"
LAUNCH_OUT=$("$SSH_BIN" vm131 "cd ~/SM80InferrenceEngine \
  && python3 tools/inspect_host.py --output .local/capture-preflight.json >/dev/null \
  && sudo rm -rf .local/vllm-cache/capture \
  && if sudo docker inspect -f '{{.State.Running}}' $CAPTURE_CONTAINER 2>/dev/null | grep -qx true; then echo 'Refusing to launch: container $CAPTURE_CONTAINER is already running' >&2; exit 5; fi \
  && (sudo docker rm $CAPTURE_CONTAINER >/dev/null 2>&1 || true) \
  && python3 tools/launch_baseline.py --execute --variant $VARIANT_Q >&2 \
  && sudo docker inspect -f '{{.Id}}' $CAPTURE_CONTAINER")
CAPTURE_CID=$(printf '%s\n' "$LAUNCH_OUT" | tr -d '\r' | tail -n 1)
if [[ ! "$CAPTURE_CID" =~ ^[a-f0-9]{12,64}$ ]]; then
  echo "Failed to capture valid container ID for $CAPTURE_CONTAINER (got: '$CAPTURE_CID')" >&2
  exit 6
fi
printf '%s\n' "$CAPTURE_CID" > "${CID_FILE}.tmp"
mv -f "${CID_FILE}.tmp" "$CID_FILE"

REMOTE_STAGE=".local/captures/layer0-$$"
printf -v CAPTURE_CONTAINER_Q '%q' "$CAPTURE_CONTAINER"
printf -v REMOTE_STAGE_Q '%q' "$REMOTE_STAGE"

"$SSH_BIN" vm131 "cd ~/SM80InferrenceEngine \
  && s=\$(date +%s) && until curl -sf -m 5 127.0.0.1:18421/health >/dev/null; do \
  [ \"\$(sudo docker inspect -f '{{.State.Status}}' $CAPTURE_CID)\" = running ] || { sudo docker logs --tail 20 $CAPTURE_CID; exit 3; }; \
  [ \$(( \$(date +%s) - s )) -lt 1500 ] || exit 4; sleep 10; done \
  && CAPTURE_CONTAINER=$CAPTURE_CONTAINER_Q bash tools/capture_layer0.sh $REMOTE_STAGE_Q \
  && sudo docker logs $CAPTURE_CID > $REMOTE_STAGE_Q/server.log 2>&1" &
CHILD_PID=$!
set +e
wait "$CHILD_PID"
capture_rc=$?
set -e
CHILD_PID=
if [ "$capture_rc" -ne 0 ]; then
  exit "$capture_rc"
fi

mkdir -p "$OUT" && rsync -a "vm131:SM80InferrenceEngine/${REMOTE_STAGE}/" "$OUT/"
"$SSH_BIN" vm131 "cd ~/SM80InferrenceEngine && rm -rf $REMOTE_STAGE_Q" || true
echo "== captured into $OUT ($(ls "$OUT" | wc -l) files)"
python3 tools/inspect_capture.py "$OUT" || echo "== inspect_capture.py flagged missing sidecars or layers"
