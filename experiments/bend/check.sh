#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
bend=${BEND_BIN:-"$repo/.local/bend/bin/bend"}
lean=${LEAN_HOME:-"$repo/.local/lean-4.34.0-linux"}
output="$repo/.local/bend-experiment"
export BEND_NO_TELEMETRY=1
mkdir -p "$output"
expected='[(4n, 3n), (2n, 0n), (0n, 3n), (0n, 0n)]'
actual=$("$bend" "$repo/experiments/bend/scheduler.bend")
[[ "$actual" == "$expected" ]]
printf '%s\n' "$actual"
policy_expected='[True{}, False{}, False{}, False{}]'
policy_actual=$("$bend" "$repo/experiments/bend/policy.bend")
[[ "$policy_actual" == "$policy_expected" ]]
printf '%s\n' "$policy_actual"
lifecycle_expected='[False{}, False{}, True{}, False{}]'
lifecycle_actual=$("$bend" "$repo/experiments/bend/lifecycle.bend")
[[ "$lifecycle_actual" == "$lifecycle_expected" ]]
printf '%s\n' "$lifecycle_actual"
"$bend" "$repo/experiments/bend/PROOF.bend"
"$bend" "$repo/experiments/bend/BUDGET_PROOF.bend"
"$bend" "$repo/experiments/bend/LIFECYCLE_PROOF.bend"
python3 "$repo/experiments/bend/generate_cases.py" > "$output/admission_cases.txt"
gzip -dc "$repo/experiments/bend/admission_cases.txt.gz" | cmp "$output/admission_cases.txt" -
"$bend" "$repo/experiments/bend/scheduler.bend" -o "$output/scheduler.mjs"
"$bend" "$repo/experiments/bend/policy.bend" -o "$output/policy.mjs"
"$bend" "$repo/experiments/bend/lifecycle.bend" -o "$output/lifecycle.mjs"
cmp "$output/policy.mjs" "$repo/runtime/bend/policy.mjs"
node "$repo/experiments/bend/check.mjs" "$output/scheduler.mjs"
node "$repo/experiments/bend/check_policy.mjs" "$output/policy.mjs" \
  "$output/admission_cases.txt"
node "$repo/experiments/bend/generate_lifecycle_cases.mjs" "$output/lifecycle.mjs" > "$output/lifecycle_cases.txt"
gzip -dc "$repo/experiments/bend/lifecycle_cases.txt.gz" | cmp "$output/lifecycle_cases.txt" -
printf 'Compiled Bend JS: 69905 exhaustive lifecycle sequences passed.\n'
export BENDTT=${BENDTT:-"$repo/.local/bendtt"}
"$bend" "$repo/experiments/bend/PROOF.bend" --verdict
"$bend" "$repo/experiments/bend/BUDGET_PROOF.bend" --verdict
"$bend" "$repo/experiments/bend/LIFECYCLE_PROOF.bend" --verdict
"$bend" "$repo/experiments/bend/scheduler.bend" -o "$output/scheduler.c"
"$bend" "$repo/experiments/bend/policy.bend" -o "$output/policy.c"
"$bend" "$repo/experiments/bend/bridge.bend" -o "$output/policy_bridge.raw.c"
python3 "$repo/experiments/bend/generate_bridge.py" --check "$output/policy_bridge.raw.c"
printf 'Committed Bend runtime artifacts are current.\n'
"$lean/bin/clang" -isystem "$lean/include/clang" -std=c11 -O3 \
  "$output/scheduler.c" -lpthread -lm -o "$output/scheduler"
"$lean/bin/clang" -isystem "$lean/include/clang" -std=c11 -O3 \
  "$output/policy.c" -lpthread -lm -o "$output/policy"
[[ "$("$output/scheduler")" == "$expected" ]]
printf 'Native Bend C: expected admission plans passed.\n'
[[ "$("$output/policy")" == "$policy_expected" ]]
printf 'Native Bend C: expected bounded-admission decisions passed.\n'
