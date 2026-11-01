#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    printf 'Usage: %s IMAGE_TAG\n' "${0##*/}" >&2
    exit 2
fi

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
image=$1
expected=$root/build/expected

for command in docker sha256sum; do
    command -v "$command" >/dev/null || {
        printf 'Required command not found: %s\n' "$command" >&2
        exit 1
    }
done

docker run --rm --network none \
    --mount "type=bind,source=$expected,target=/expected,readonly" \
    --entrypoint /bin/bash "$image" -c '
        set -u
        failed=0
        cat /expected/vllm-sha256.txt /expected/vllm-so-sha256.txt > /tmp/vllm-all-sha256.txt
        cd /build/vllm || exit 1

        if ! sha256sum --check --quiet /tmp/vllm-all-sha256.txt; then
            printf "FAIL: vLLM file hash mismatches or missing files\n" >&2
            failed=1
        fi

        find vllm -type f ! -path "*/__pycache__/*" -printf "%p\n" | sort > /tmp/actual-files.txt
        cut -c67- /tmp/vllm-all-sha256.txt | sort > /tmp/expected-files.txt
        file_difference=$(comm -3 /tmp/expected-files.txt /tmp/actual-files.txt)
        if [[ -n $file_difference ]]; then
            printf "FAIL: unexpected or missing vLLM files (expected-only lines have no indent; image-only lines have one leading tab):\n%s\n" "$file_difference" >&2
            failed=1
        fi

        find /opt/v/lib/python3.12/site-packages -mindepth 1 -maxdepth 1 \
            -type d -name "*.dist-info" -printf "%f\n" | sort > /tmp/actual-distributions.txt
        distribution_difference=$(comm -3 /expected/venv-distributions.txt /tmp/actual-distributions.txt)
        if [[ -n $distribution_difference ]]; then
            printf "FAIL: unexpected or missing venv distributions (expected-only lines have no indent; image-only lines have one leading tab):\n%s\n" "$distribution_difference" >&2
            failed=1
        fi

        if ! sha256sum --check --quiet /expected/ple-ssd-io-sha256.txt; then
            printf "FAIL: PLE helper hash mismatch\n" >&2
            failed=1
        fi

        if [[ $failed -eq 0 ]]; then
            printf "PASS: %s vLLM files, %s venv distributions, and /opt/ple_ssd_io.so match the retained image.\n" "$(wc -l < /tmp/expected-files.txt)" "$(wc -l < /expected/venv-distributions.txt)"
        fi
        exit "$failed"
    '
