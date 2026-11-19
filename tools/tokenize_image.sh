#!/bin/bash
# Run tools/tokenize_prompt.py with the retained image's offline transformers installation.
set -euo pipefail
if [[ ${1:-} == --kill-container ]]; then
  # sm80-serve kills a timed-out --serve helper's container by name (see serve/tokenizer.rs).
  exec ${DOCKER:-sudo docker} kill "$2"
fi
if [[ $# -lt 3 || $1 != --checkpoint-dir ]]; then
  echo "usage: tokenize_image.sh --checkpoint-dir DIR (--prompt TEXT | --decode-ids IDS | --raw-ids IDS)" >&2
  exit 2
fi
CHECKPOINT=$(readlink -f "$2")
REPO=$(cd "$(dirname "$0")/.." && pwd)
shift 2
IMAGE=${SM80_TOKENIZER_IMAGE:-qwen38-pp2:rebuilt}
# --serve speaks the line protocol on stdin/stdout; docker needs -i to forward stdin.
INTERACTIVE=()
for arg in "$@"; do [[ $arg == --serve ]] && INTERACTIVE=(-i); done
NAME=()
[[ -n ${SM80_TOKENIZER_CONTAINER:-} ]] && NAME=(--name "$SM80_TOKENIZER_CONTAINER")
exec ${DOCKER:-sudo docker} run --rm --network none "${INTERACTIVE[@]}" "${NAME[@]}" \
  -e "SM80_TOKENIZER_PREFIX_CACHE=${SM80_TOKENIZER_PREFIX_CACHE:-0}" \
  -v "$REPO:/repo:ro" -v "$CHECKPOINT:$CHECKPOINT:ro" \
  --entrypoint /opt/v/bin/python "$IMAGE" \
  /repo/tools/tokenize_prompt.py --checkpoint-dir "$CHECKPOINT" "$@"
