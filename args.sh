#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

usage() {
    echo "Usage: bash args.sh [--dry-run] [DATASET|all] [1|2|3|all] [pair|baseline|proposed|ablations]"
    echo "Datasets: cub, omnibenchmark, imageneta, cifar224, imagenetr, vtab"
    echo "Default: cub 1 pair. Ablations are available on cub only."
}

preview=false
if [[ ${1:-} == --dry-run ]]; then preview=true; shift; fi
case ${1:-} in -h|--help) usage; exit 0 ;; esac
dataset=${1-cub}
seed=${2-1}
mode=${3-pair}
datasets=(cub omnibenchmark imageneta cifar224 imagenetr vtab)
seeds=(1 2 3)
variants=(identity no_consistency no_supcon no_prototype last_epoch unpaired class_only)

if (( $# > 3 )); then usage >&2; exit 2; fi
case "$dataset" in
    all) ;;
    cub|omnibenchmark|imageneta|cifar224|imagenetr|vtab) datasets=("$dataset") ;;
    *) usage >&2; exit 2 ;;
esac
case "$seed" in
    all) ;;
    1|2|3) seeds=("$seed") ;;
    *) usage >&2; exit 2 ;;
esac
case "$mode" in
    pair|baseline|proposed) ;;
    ablations) if [[ $dataset != cub ]]; then usage >&2; exit 2; fi ;;
    *) usage >&2; exit 2 ;;
esac

train() {
    local method=$1
    shift
    local dir="$root/$method"
    if [[ -s "$dir/result.json" ]]; then
        echo "Skipping completed run $dir"
        return
    fi
    local cmd=(python train.py --dataset "$dataset" --seed "$seed" --method "$method" "$@")
    if [[ -s "$dir/latest.pt" ]]; then cmd+=(--resume); fi
    echo "${cmd[*]}"
    if [[ $preview == false ]]; then "${cmd[@]}"; fi
}

for dataset in "${datasets[@]}"; do
    for seed in "${seeds[@]}"; do
        root="runs/$dataset/seed$seed"
        if [[ $mode == pair || $mode == baseline ]]; then
            train baseline
        elif [[ ! -s "$root/baseline/task_00.pt" ]]; then
            train baseline --task-zero-only
        fi
        case "$mode" in
            pair|proposed) train proposed ;;
            ablations) for variant in "${variants[@]}"; do train "$variant"; done ;;
        esac
    done
done
