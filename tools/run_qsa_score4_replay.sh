#!/usr/bin/env bash
set -euo pipefail
umask 077

die() {
    echo "$*" >&2
    exit 1
}

usage() {
    die "Usage: $0 --dry-run CAPTURES INPUTS OUTPUT_DIR | --execute GPU-UUID CAPTURES INPUTS OUTPUT_DIR"
}

bundle=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
mode=${1:-}
shift || usage
docker_gpu=()
replay=()

case "$mode" in
    --dry-run)
        [[ $# == 3 ]] || usage
        result=plan.json
        ;;
    --execute)
        [[ $# == 4 ]] || usage
        gpu=$1
        shift
        [[ $gpu =~ ^GPU-[[:xdigit:]]{8}(-[[:xdigit:]]{4}){3}-[[:xdigit:]]{12}$ ]] || die "Use a physical GPU UUID"
        result="$gpu.jsonl"
        ;;
    *)
        usage
        ;;
esac

captures=$(realpath -e "$1")
inputs=$(realpath -e "$2")
output=$(realpath -e "$3")
[[ -d $captures && -d $inputs && -d $output ]] || die "Capture, sidecar and output directories must exist"
[[ ! -e $output/$result && ! -L $output/$result ]] || die "Output already exists: $output/$result"
(cd "$bundle" && sha256sum -c SHA256SUMS)
if [[ $mode == --execute ]]; then
    [[ -s $output/plan.json ]] || die "Run CPU validation first"
    read -r actual capability free extra < <(
        nvidia-smi -i "$gpu" --query-gpu=uuid,compute_cap,memory.free --format=csv,noheader,nounits | tr -d ','
    )
    [[ $actual == "$gpu" && $capability == 8.0 && $free =~ ^[0-9]+$ && -z $extra ]] ||
        die "Expected one physical SM80 card"
    (( free >= 2048 )) || die "GPU $gpu has less than 2048 MiB free"
    active=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
    [[ -z $active ]] || die "GPU $gpu has active compute processes"
    docker_gpu=(--gpus "device=$gpu")
    replay=(--execute --physical-gpu "$gpu" --plan /results/plan.json)
fi

image=$(docker image inspect qwen38-pp2:rebuilt --format '{{.Id}}')
[[ $image =~ ^sha256:[[:xdigit:]]{64}$ ]] || die "Expected an immutable image ID"
printf 'QSA score4 %s image=%s physical_gpu=%s output=%s\n' "$mode" "$image" "${gpu:-none}" "$result"
exec docker run --rm --network none --user "$(id -u):$(id -g)" \
    "${docker_gpu[@]}" \
    --mount "type=bind,source=$bundle,target=/bundle,readonly" \
    --mount "type=bind,source=$captures,target=/captures,readonly" \
    --mount "type=bind,source=$inputs,target=/inputs,readonly" \
    --mount "type=bind,source=$output,target=/results" \
    -e PYTHONDONTWRITEBYTECODE=1 -e "QSA_REPLAY_IMAGE_ID=$image" \
    --entrypoint /opt/v/bin/python "$image" -u /bundle/source/tools/bench_qsa_score4.py \
    --captures /captures --inputs /inputs --stock /bundle/stock --candidate /bundle/packed \
    --out "/results/$result" "${replay[@]}"
