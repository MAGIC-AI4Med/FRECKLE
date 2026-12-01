#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo 'Usage: run_benchmark.sh train DATA FEATURES RUNS'
    echo '       run_benchmark.sh evaluate DATA FEATURES RUNS EVALUATION'
}

if [[ ${1:-} == --help ]]; then
    usage
    exit 0
fi
if ! { [[ ${1:-} == train && $# == 4 ]] || [[ ${1:-} == evaluate && $# == 5 ]]; }; then
    usage >&2
    exit 2
fi

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
mode=$1
data=$2
features=$3
runs=$4
for dataset in stnet her2st scc; do
    for fold in 0 1 2 3 4 5 6 7; do
        fold_dir="$runs/$dataset/fold_$fold"
        common=(--dataset "$dataset" --fold "$fold" --data-root "$data" --features "$features")
        if [[ $mode == train ]]; then
            resume=()
            if [[ -f $fold_dir/run.json ]]; then
                resume=(--resume)
            fi
            python "$repo/main.py" train "${common[@]}" --out "$runs" "${resume[@]}"
        else
            python "$repo/main.py" evaluate "${common[@]}" --checkpoint "$fold_dir/selected.pt" --out "$5"
        fi
    done
done

if [[ $mode == evaluate ]]; then
    python "$repo/main.py" summarize --runs "$5"
fi
