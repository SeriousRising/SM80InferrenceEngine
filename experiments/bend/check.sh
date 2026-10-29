#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
bend=${BEND_BIN:-"$repo/.local/bend/bin/bend"}
output="$repo/.local/bend-experiment"
export BEND_NO_TELEMETRY=1
mkdir -p "$output"
expected='[(4n, 3n), (2n, 0n), (0n, 3n), (0n, 0n)]'
actual=$("$bend" "$repo/experiments/bend/scheduler.bend")
[[ "$actual" == "$expected" ]]
printf '%s\n' "$actual"
"$bend" "$repo/experiments/bend/PROOF.bend"
"$bend" "$repo/experiments/bend/scheduler.bend" -o "$output/scheduler.mjs"
node "$repo/experiments/bend/check.mjs" "$output/scheduler.mjs"
export BENDTT=${BENDTT:-"$repo/.local/bendtt"}
"$bend" "$repo/experiments/bend/PROOF.bend" --verdict
"$bend" "$repo/experiments/bend/scheduler.bend" -o "$output/scheduler.c"
lean="$repo/.local/lean-4.34.0-linux"
"$lean/bin/clang" -isystem "$lean/include/clang" -std=c11 -O3 \
  "$output/scheduler.c" -lpthread -lm -o "$output/scheduler"
[[ "$("$output/scheduler")" == "$expected" ]]
printf 'Native Bend C: expected admission plans passed.\n'
