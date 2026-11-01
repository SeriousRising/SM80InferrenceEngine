#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"

tag=${IMAGE_TAG:-qwen38-pp2:rebuilt}
cache=${DOWNLOAD_DIR:-$root/.local/rebuild/downloads}
context=$root/.local/rebuild/context
recovered_wheel=${RECOVERED_WHEEL:-$root/.local/recovered/upstream-vllm-wheel.whl}
source_name=vllm-a5a30471.tar.gz
wheel_name='vllm-0.29.1rc1.dev402+ga5a30471f-cp38-abi3-manylinux_2_28_x86_64.whl'
uv_name=uv-0.13.5-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
source_url=https://codeload.github.com/vllm-project/vllm/tar.gz/a5a30471ff2bb7f0824f2da10e358af98d304472
wheel_url='https://wheels.vllm.ai/a5a30471ff2bb7f0824f2da10e358af98d304472/vllm-0.29.1rc1.dev402%2Bga5a30471f-cp38-abi3-manylinux_2_28_x86_64.whl'
uv_url="https://files.pythonhosted.org/packages/py3/u/uv/$uv_name"
source_sha=4e02d9fe02a5a5b39dbcc5186315197b3d106840e2f1088feed858d6787e6da3
wheel_sha=ec0afb6db9f6035f9226fb7f497467db010ac3c59c3ec67250753575a0fe4855
uv_sha=fa8d26e08e34c29c0c4e820cf3181757086d547240b4f4d31ff1d8bd810ca946

check_hash() {
    printf '%s  %s\n' "$1" "$2" | sha256sum --check --status
}

fetch() {
    local url=$1 expected=$2 destination=$3 recovered=${4:-}
    if [[ -f $destination ]] && check_hash "$expected" "$destination"; then
        printf 'Using cached %s\n' "${destination##*/}"
        return
    fi
    if [[ -n $recovered && -f $recovered ]]; then
        check_hash "$expected" "$recovered"
        cp -- "$recovered" "$destination"
        printf 'Copied recovered %s\n' "${destination##*/}"
        return
    fi
    printf 'Downloading %s\n' "${destination##*/}"
    curl --proto '=https' --tlsv1.2 -fL --retry 3 "$url" -o "$destination.tmp"
    check_hash "$expected" "$destination.tmp"
    mv -- "$destination.tmp" "$destination"
}

for command in curl docker sha256sum; do
    command -v "$command" >/dev/null || {
        printf 'Required command not found: %s\n' "$command" >&2
        exit 1
    }
done

mkdir -p "$cache" "$context/artifacts"
sha256sum --check build/patches/SHA256SUMS
fetch "$source_url" "$source_sha" "$cache/$source_name"
fetch "$wheel_url" "$wheel_sha" "$cache/$wheel_name" "$recovered_wheel"
fetch "$uv_url" "$uv_sha" "$cache/$uv_name"

cp build/Dockerfile build/pylock.toml "$context/"
rm -rf "$context/patches"
cp -a build/patches "$context/patches"
cp -- "$cache/$source_name" "$cache/$wheel_name" "$cache/$uv_name" "$context/artifacts/"

printf 'Known downloads: 5.621 GB (base 1.646 GB; Python wheels 3.600 GB; vLLM 0.316 GB; source 0.043 GB; uv 0.017 GB), plus Ubuntu/CUDA apt packages.\n'
DOCKER_BUILDKIT=${DOCKER_BUILDKIT:-1} docker build --file "$context/Dockerfile" --tag "$tag" "$@" "$context"
printf 'Built %s\n' "$tag"
