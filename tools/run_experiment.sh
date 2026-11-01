#!/bin/bash
# run_experiment.sh <variant.json|baseline> [label]: on VM131 inside an approved window, replace the running
# sm80-qwen-* container with this configuration, wait for health, run the quality gate and benchmark suite,
# and keep server logs. Leaves the server running; the next run or the window unit stops it.
set -euo pipefail
cd "$(dirname "$0")/.."
V=${1:?variant json or baseline}
if [ "$V" = baseline ]; then NAME=sm80-qwen-baseline; LAUNCH=(); LABEL=${2:-baseline}
else NAME=sm80-qwen-$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["name"])' "$V"); LAUNCH=(--variant "$V"); LABEL=${2:-$(basename "$V" .json)}; fi
OUT=.local/runs/$(date -u +%Y%m%dT%H%M%SZ)-$LABEL; mkdir -p "$OUT"
running=$(sudo docker ps -q --filter name='^sm80-qwen-')
[ -z "$running" ] || sudo docker stop -t 60 $running >/dev/null
if sudo docker inspect "$NAME" >/dev/null 2>&1; then sudo docker logs "$NAME" > "$OUT/previous-container.log" 2>&1; sudo docker rm "$NAME" >/dev/null; fi
for i in $(seq 60); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)" -lt 1000 ] && break; sleep 2; done
python3 tools/launch_baseline.py --execute "${LAUNCH[@]}" > "$OUT/launch.txt"
start=$(date +%s)
until curl -sf -m 5 127.0.0.1:18421/health >/dev/null; do
  if [ "$(sudo docker inspect -f '{{.State.Status}}' "$NAME")" != running ]; then
    sudo docker logs "$NAME" > "$OUT/server.log" 2>&1; echo "FAILED_START $OUT"; tail -5 "$OUT/server.log"; exit 3; fi
  [ $(( $(date +%s) - start )) -lt 2700 ] || { sudo docker logs "$NAME" > "$OUT/server.log" 2>&1; echo "STARTUP_TIMEOUT $OUT"; exit 4; }
  sleep 10
done
echo "startup_seconds=$(( $(date +%s) - start ))" | tee "$OUT/startup.txt"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader > "$OUT/gpu-memory.txt"
python3 tools/quality_gate.py --output "$OUT/quality.json" || echo "QUALITY_FAIL $OUT (see failures in quality.json)"
python3 tools/bench_suite.py --label "$LABEL" --output "$OUT/bench.json" ${CELLS:+--cells "$CELLS"}
sudo docker logs "$NAME" > "$OUT/server.log" 2>&1
echo "DONE $OUT"
