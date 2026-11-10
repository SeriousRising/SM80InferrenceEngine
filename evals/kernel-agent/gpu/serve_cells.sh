#!/bin/bash
# Runs on VM131 inside an approved window. Adapted from the script that produced the Unit CCCC
# numbers (2026-11-09); this copy has NOT been run yet.
#   serve_cells.sh RUN BIN DIR TAG CELLS [extra sm80-serve flags...]
# One server start per call: six greedy prompts solo and concurrently (reply texts saved for the
# ids gate), optional reset check, bench_suite cells, rig-state log. Starts and stops only its own
# sm80-serve process.
set -uo pipefail
RUN=$1; BIN=$2; DIR=$3; TAG=$4; CELLS=$5; shift 5
L=$HOME/SM80InferrenceEngine/.local
G=$L/generation
OUT=$L/kae/$RUN
mkdir -p "$OUT"
cd "$HOME/$DIR/runtime" || exit 2
COMMON="--pp-split ${PP_SPLIT:-28} --rank0-package ../.local/packages/layers0-27.ref.qep --rank1-package ../.local/packages/layers24-47.ref.qep --checkpoint-dir /mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4 --kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 --moe-backend marlin --marlin-kernels ../build/kernels/marlin_moe --moe-align warp --w8a16-backend marlin --marlin-dense-kernels ../build/kernels/marlin_dense --marlin-dense-tiles wide --small-gemm fused --w8a16-tuning ../.local/timing/w8a16-tuning-uu.json --hc-kernels fused-exact --gdn-kernels fused-batch --prefill-chunk 80 --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep --draft-head w8a16 --draft-vocab ../.local/draft-ids-65536.json --cuda-graph --max-context 4096 --device0 0 --device1 1 --tokenizer-command ../tools/tokenize_image.sh"
nvidia-smi --query-gpu=index,name,driver_version,pcie.link.gen.current,pcie.link.width.current,power.limit,temperature.gpu,clocks.current.sm,memory.used --format=csv,noheader > "$OUT/rig-$TAG.csv"
nohup "$L/bin/$BIN" --listen 127.0.0.1:18431 --pp-peer on $COMMON "$@" > "$OUT/serve-$TAG.log" 2>&1 &
SERVE=$!
curl -s --retry 90 --retry-delay 10 --retry-connrefused --retry-all-errors -o /dev/null -w "== $TAG health %{http_code}\n" http://127.0.0.1:18431/health
python3 - "$TAG" "$OUT" <<'PY'
import json, sys, urllib.request, concurrent.futures as cf
tag, OUT = sys.argv[1:3]
P = ["List the integers from 1 through 20, separated by spaces.", "Explain how a hash table handles collisions.", "Explain in detail how a steam turbine converts heat into electricity, step by step.", "Write a short poem about autumn leaves.", "What are the main differences between TCP and UDP?", "Describe the water cycle for a ten-year-old."]
def ask(p):
    body = json.dumps({"model": "qwen3.8-flash-next", "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 160, "messages": [{"role": "user", "content": p}]}).encode()
    return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18431/v1/chat/completions", body, {"content-type": "application/json"}), timeout=900))["choices"][0]["message"]["content"]
solo = [ask(p) for p in P]
with cf.ThreadPoolExecutor(len(P)) as ex:
    conc = list(ex.map(ask, P))
json.dump({"solo": solo, "concurrent": conc}, open("%s/ids-%s.json" % (OUT, tag), "w"))
PY
if [ "${RESET_CHECK:-0}" = 1 ]; then
  curl -s -X POST http://127.0.0.1:18431/v1/chat/completions -H "content-type: application/json" -d @$G/ccc-hash.json > "$OUT/hash-1-$TAG.json"
  curl -s -X POST http://127.0.0.1:18431/v1/chat/completions -H "content-type: application/json" -d @$G/ccc-long.json -o "$OUT/long-$TAG.json"
  curl -sN --max-time 1 -X POST http://127.0.0.1:18431/v1/chat/completions -H "content-type: application/json" -d @$G/ccc-hash-stream.json > /dev/null || true
  curl -s -X POST http://127.0.0.1:18431/v1/chat/completions -H "content-type: application/json" -d @$G/ccc-hash.json > "$OUT/hash-2-$TAG.json"
fi
(cd .. && python3 tools/bench_suite.py --cells "$CELLS" --sampling greedy-nothink --base-url http://127.0.0.1:18431/v1 --label "$RUN-$TAG" --output "$OUT/bench-$TAG.json" 2>&1 | grep -E "decode_c|warmup")
curl -s -o /dev/null -w "$TAG health after %{http_code}\n" http://127.0.0.1:18431/health
kill -TERM $SERVE
for i in $(seq 30); do kill -0 $SERVE 2>/dev/null || break; sleep 1; done
kill -9 $SERVE 2>/dev/null; wait $SERVE 2>/dev/null
grep -aiE "panic|error" "$OUT/serve-$TAG.log" | head -3
