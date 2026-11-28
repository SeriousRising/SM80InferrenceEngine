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

if [ "${CAPTURE_CONTAINER+set}" != set ]; then
  CAPTURE_CONTAINER=$(resolve_capture_container "$VARIANT")
fi
if [[ ! "$CAPTURE_CONTAINER" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]]; then
  echo "Invalid CAPTURE_CONTAINER: '$CAPTURE_CONTAINER'" >&2
  exit 1
fi

STOP_CONTAINER_CMD="sudo docker ps -q --filter \"name=^${CAPTURE_CONTAINER}\$\" | xargs -r sudo docker stop -t 60"

UNIT_STARTED=0
LOCK_HELD=0
MAYA_STOPPED=0
CAPTURE_LAUNCHED=0

lock_is_held() {
  local main_pid
  systemctl --user is-active --quiet "$UNIT" || return 1
  main_pid=$(systemctl --user show -p MainPID --value "$UNIT" 2>/dev/null || true)
  [[ "$main_pid" =~ ^[1-9][0-9]*$ ]] || return 1
  pgrep -P "$main_pid" >/dev/null 2>&1
}

restore_maya() {
  local rc=$?
  set +e
  if [ "$CAPTURE_LAUNCHED" -eq 1 ]; then
    echo "== stopping capture container $CAPTURE_CONTAINER $(date -u +%T)"
    ssh vm131 "$STOP_CONTAINER_CMD" >/dev/null
  fi
  if [ "$UNIT_STARTED" -eq 1 ]; then
    systemctl --user stop "$UNIT" 2>/dev/null
  fi
  if [ "$LOCK_HELD" -eq 1 ] && [ "$MAYA_STOPPED" -eq 1 ]; then
    echo "== restoring Maya $(date -u +%T)"
    # The same command keep-serving runs, under the same lock, so the two can never race.
    getsecret llm/cmp170hx | flock "$LOCK" ssh vm131 "IFS= read -r K; export STRATA_API_KEY=\"\$K\"; \
      curl -sf -m 5 127.0.0.1:8080/health >/dev/null && exit 0; bash $D/serve.sh stop >/dev/null; \
      cp $D/strata/data/dsv41/profile-blend.bin $D/models/GSQ-RCO/IQ2_XXS/maya-pack/expert-profile.bin; \
      bash $D/serve.sh start $D/maya-gsq-spy2y.json maya lan && for i in \$(seq 1 360); do \
      curl -sf -m 5 127.0.0.1:8080/health >/dev/null && echo MAYA_UP && exit 0; sleep 5; done; exit 1"
    getsecret llm/cmp170hx | ssh vm131 'IFS= read -r K; nvidia-smi --query-compute-apps=process_name --format=csv,noheader | sort | uniq -c;
      curl -s -m 180 -H "Authorization: Bearer $K" -H "Content-Type: application/json" 127.0.0.1:8080/v1/chat/completions \
      -d "{\"model\":\"deepseek-v4.1-flash\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17*23? Reply with only the number.\"}],\"max_tokens\":512,\"reasoning_effort\":\"low\"}" \
      | python3 -c "import json,sys; print(\"maya check:\", json.load(sys.stdin)[\"choices\"][0][\"message\"].get(\"content\"))"'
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

systemd-run --user --unit="$UNIT" --description="SM80 layer-0 capture window ($MINUTES min)" \
  -p ExecStopPost="/usr/bin/ssh vm131 '$STOP_CONTAINER_CMD'" \
  flock "$LOCK" sleep $(( MINUTES * 60 )) >/dev/null
UNIT_STARTED=1

for (( i = 1; i <= LOCK_POLL_ATTEMPTS; i++ )); do
  if lock_is_held; then
    LOCK_HELD=1
    break
  fi
  if [ "$i" -lt "$LOCK_POLL_ATTEMPTS" ] && [ "$LOCK_POLL_SLEEP" != "0" ]; then
    sleep "$LOCK_POLL_SLEEP"
  fi
done

if [ "$LOCK_HELD" -ne 1 ]; then
  echo "Timed out waiting for $UNIT to acquire $LOCK after $LOCK_POLL_ATTEMPTS attempts" >&2
  exit 2
fi

echo "== window held $(date -u +%T); stopping Maya"
MAYA_STOPPED=1
ssh vm131 "bash $D/serve.sh stop"
tools/sync_vm131.sh

CAPTURE_LAUNCHED=1
printf -v VARIANT_Q '%q' "$VARIANT"
ssh vm131 "cd ~/SM80InferrenceEngine && python3 tools/inspect_host.py --output .local/capture-preflight.json >/dev/null \
  && sudo rm -rf .local/vllm-cache/capture && (sudo docker rm $CAPTURE_CONTAINER >/dev/null 2>&1 || true) && python3 tools/launch_baseline.py --execute --variant $VARIANT_Q \
  && s=\$(date +%s) && until curl -sf -m 5 127.0.0.1:18421/health >/dev/null; do \
  [ \"\$(sudo docker inspect -f '{{.State.Status}}' $CAPTURE_CONTAINER)\" = running ] || { sudo docker logs --tail 20 $CAPTURE_CONTAINER; exit 3; }; \
  [ \$(( \$(date +%s) - s )) -lt 1500 ] || exit 4; sleep 10; done && bash tools/capture_layer0.sh .local/captures/layer0 \
  && sudo docker logs $CAPTURE_CONTAINER > .local/captures/layer0/server.log 2>&1"

mkdir -p "$OUT" && rsync -a vm131:SM80InferrenceEngine/.local/captures/layer0/ "$OUT/"
echo "== captured into $OUT ($(ls "$OUT" | wc -l) files)"
python3 tools/inspect_capture.py "$OUT" || echo "== inspect_capture.py flagged missing sidecars or layers"
