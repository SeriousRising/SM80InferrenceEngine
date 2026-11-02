#!/bin/bash
# Run tools/tokenize_prompt.py with the retained image's offline transformers installation.
set -euo pipefail
if [[ $# -lt 3 || $1 != --checkpoint-dir ]]; then
  echo "usage: tokenize_image.sh --checkpoint-dir DIR (--prompt TEXT | --decode-ids IDS | --raw-ids IDS)" >&2
  exit 2
fi
CHECKPOINT=$(readlink -f "$2")
REPO=$(cd "$(dirname "$0")/.." && pwd)
shift 2
IMAGE=${SM80_TOKENIZER_IMAGE:-qwen38-pp2:rebuilt}
${DOCKER:-sudo docker} run --rm --network none \
  -v "$REPO:/repo:ro" -v "$CHECKPOINT:$CHECKPOINT:ro" \
  --entrypoint /opt/v/bin/python "$IMAGE" \
  /repo/tools/tokenize_prompt.py --checkpoint-dir "$CHECKPOINT" "$@"
