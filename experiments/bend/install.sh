#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd -- "$repo"
mkdir -p .local

# Pin official release archives; install nothing outside this checkout.
fetch() {
  local file=$1 url=$2 digest=$3
  if [[ ! -f "$file" ]]; then
    curl --proto '=https' --tlsv1.2 -fsSL "$url" -o "$file"
  fi
  printf '%s  %s\n' "$digest" "$file" | sha256sum -c -
}

fetch .local/bend-2.0.39-linux-x64.tar.gz \
  https://github.com/bendlang/bend/releases/download/v2.0.39/bend-2.0.39-linux-x64.tar.gz \
  6cf462fd8f70b094a4950ebb709a9c4ffd8f1d1189d9cedf1fd63cd5d041c7ab
tar -xzf .local/bend-2.0.39-linux-x64.tar.gz -C .local
fetch .local/lean-4.34.0-linux.tar.zst \
  https://github.com/leanprover/lean4/releases/download/v4.34.0/lean-4.34.0-linux.tar.zst \
  caaa98356098c85dc0fcbbd28e1ec66f39eb6551829972b752ff20e1286b646b
tar --zstd -xf .local/lean-4.34.0-linux.tar.zst -C .local
.local/lean-4.34.0-linux/bin/lean -c .local/bendtt.c .local/bend/bend2/bendtt.lean
.local/lean-4.34.0-linux/bin/leanc -O3 -DNDEBUG .local/bendtt.c -o .local/bendtt
BEND_NO_TELEMETRY=1 .local/bend/bin/bend version
