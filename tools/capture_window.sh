#!/bin/bash
# capture_window.sh [MINUTES]: run on the DESKTOP during a GPU window Cody approved. Holds the shared ds41-vm131
# lock with an rw-* unit (keep-serving skips while one is active), stops Maya, runs the vLLM capture on VM131
# (VARIANT, default experiments/vllm/capture-layer0.json = layers 0-3; experiments/vllm/capture-rank0.json = layers
# 0-23 with light layers 4-23), copies it back to .local/captures/$CAPTURE_NAME-<time>, lists it with
# inspect_capture.py, and always restores and verifies Maya on exit, including after a failed step.
set -euo pipefail
cd "$(dirname "$0")/.."
MINUTES=${1:-40}
UNIT=rw-sm80-capture
LOCK=$HOME/.local/state/ds41-vm131.lock
D=/mnt/cmpmodel/ds41
VARIANT=${VARIANT:-experiments/vllm/capture-layer0.json}
OUT=.local/captures/${CAPTURE_NAME:-layers0-3}-$(date -u +%Y%m%dT%H%M%SZ)

restore_maya() {
  set +e
  echo "== restoring Maya $(date -u +%T)"
  ssh vm131 'sudo docker ps -q --filter name=^sm80- | xargs -r sudo docker stop -t 60' >/dev/null
  systemctl --user stop "$UNIT" 2>/dev/null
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
}

systemctl --user is-active --quiet "$UNIT" && { echo "$UNIT already active"; exit 1; }
systemd-run --user --unit="$UNIT" --description="SM80 layer-0 capture window ($MINUTES min)" \
  -p ExecStopPost="/usr/bin/ssh vm131 'sudo docker ps -q --filter name=^sm80- | xargs -r sudo docker stop -t 60'" \
  flock "$LOCK" sleep $(( MINUTES * 60 )) >/dev/null
trap restore_maya EXIT
for i in $(seq 1 120); do pgrep -f "flock $LOCK sleep $(( MINUTES * 60 ))" >/dev/null \
  && pgrep -P "$(pgrep -f "flock $LOCK sleep $(( MINUTES * 60 ))" | head -1)" >/dev/null && break; sleep 5; done
echo "== window held $(date -u +%T); stopping Maya"
ssh vm131 "bash $D/serve.sh stop"
tools/sync_vm131.sh
ssh vm131 'cd ~/SM80InferrenceEngine && python3 tools/inspect_host.py --output .local/capture-preflight.json >/dev/null \
  && sudo rm -rf .local/vllm-cache/capture && sudo docker rm sm80-qwen-capture-layer0 >/dev/null 2>&1; python3 tools/launch_baseline.py --execute --variant '"$VARIANT"' \
  && s=$(date +%s) && until curl -sf -m 5 127.0.0.1:18421/health >/dev/null; do \
  [ "$(sudo docker inspect -f "{{.State.Status}}" sm80-qwen-capture-layer0)" = running ] || { sudo docker logs --tail 20 sm80-qwen-capture-layer0; exit 3; }; \
  [ $(( $(date +%s) - s )) -lt 1500 ] || exit 4; sleep 10; done && bash tools/capture_layer0.sh .local/captures/layer0 \
  && sudo docker logs sm80-qwen-capture-layer0 > .local/captures/layer0/server.log 2>&1'
mkdir -p "$OUT" && rsync -a vm131:SM80InferrenceEngine/.local/captures/layer0/ "$OUT/"
echo "== captured into $OUT ($(ls "$OUT" | wc -l) files)"
python3 tools/inspect_capture.py "$OUT" || echo "== inspect_capture.py flagged missing sidecars or layers"
