#!/bin/bash
# capture_layer0.sh [output-dir]: query the running capture variant and copy its private captures locally.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-.local/captures/layer0-$(date -u +%Y%m%dT%H%M%SZ)}
NAME=${CAPTURE_CONTAINER:-sm80-qwen-capture-layer0}
cleanup_arm() {
  sudo rm -f .local/vllm-cache/capture/ARM
}
trap cleanup_arm EXIT
mkdir -p "$OUT"
sudo docker exec "$NAME" rm -rf /root/.cache/capture
sudo docker exec "$NAME" mkdir -p /root/.cache/capture
sudo docker exec "$NAME" touch /root/.cache/capture/ARM
# CAPTURE_TIMEOUT (s, default 1800) bounds the request: recording a long chunked prefill takes minutes.
# CAPTURE_PROMPT_FILE prepends a document (e.g. ~9,000 characters to push decode past 2,048 positions).
python3 - "${CAPTURE_PROMPT_FILE:-}" <<'PY' > "$OUT/request.json"
import json, sys
question = "List the integers from 1 through 20, separated by spaces."
document = open(sys.argv[1]).read() if sys.argv[1] else ""
content = f"{document}\n\nIgnore the text above. {question}" if document else question
print(json.dumps({"model": "qwen3.8-flash-next", "messages": [{"role": "user", "content": content}],
                  "temperature": 0, "seed": 0, "max_tokens": 64, "chat_template_kwargs": {"enable_thinking": False}}))
PY
curl -fsS --max-time "${CAPTURE_TIMEOUT:-1800}" http://127.0.0.1:18421/v1/chat/completions \
  -H 'Content-Type: application/json' -d @"$OUT/request.json" > "$OUT/response.json"
sudo cp -R .local/vllm-cache/capture/. "$OUT"/ && sudo chown -R "$(id -u):$(id -g)" "$OUT" && rm -f "$OUT/ARM"
# A leftover ARM would arm the next server during startup warmup and fill the early step files.
sudo rm -f .local/vllm-cache/capture/ARM
python3 - "$OUT" <<'PY'
from pathlib import Path
import sys
root = Path(sys.argv[1])
# PP ranks write separate directories (rank 0 top-level, rank 1 under rank24/);
# a rank-1-only capture leaves the top level empty, so assert per present directory.
directories = [d for d in [root, *sorted(root.glob("rank*"))] if any(d.glob("*.npz"))]
assert directories, f"no .npz captures under {root} or its rank*/ subdirectories"
for directory in directories:
    steps = sorted(directory.glob("*.npz"))
    prefills = [path for path in steps if path.name.startswith("prefill_")]
    decodes = [path for path in steps if path.name.startswith("decode_")]
    assert len(prefills) >= 1, f"{directory}: expected at least 1 prefill chunk, found {len(prefills)}"
    assert len(decodes) == 8, f"{directory}: expected exactly 8 decode captures, found {len(decodes)}"
    assert all(path.with_suffix(".json").is_file() for path in steps), "every .npz needs its .json sidecar"
    print(f"Captured {len(steps)} steps ({len(prefills)} prefill chunk(s), {len(decodes)} decode) under {directory}")
PY
