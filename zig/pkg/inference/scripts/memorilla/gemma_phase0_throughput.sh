#!/usr/bin/env bash
# Copyright 2026 Antfly, Inc.
# SPDX-License-Identifier: Apache-2.0
# Two-GPU probes for docs/plans/memorilla-gemma-pair.md section 7.9 step 5.
set -euo pipefail

scripts=$(cd "$(dirname "$0")" && pwd)
trainer="$scripts/gemma_soft_memory.py"
out=${1:?Pass a new output directory for the throughput probes}
mkdir -p "$(dirname "$out")"
mkdir "$out"
launch=(torchrun --standalone --nproc_per_node 2)
subset=(--require-full --recipes stage1,stage2-replay,stage3)
inputs=(--data-root "$out/data" --vector-store "$out/store")

python -u "$trainer" subset "${subset[@]}" --train-rows 2048 --eval-rows 128 --output "$out/data"
"${launch[@]}" "$trainer" precompute "${inputs[@]}" "${subset[@]}" > "$out/precompute.log"

# Stop on any error except a probe exceeding GPU memory. Never reuse a
# failed trial, even when the prior batch happened to fit.
probe_recipe() {
    local recipe=$1 batch trial
    local -a sizes trials=()
    shift
    case "$recipe" in
        stage1|stage2-replay-pooled) sizes=(4 8 16) ;;
        stage3) sizes=(2 4 8) ;;
        personalization-*) sizes=(1 2) ;;
    esac
    for batch in "${sizes[@]}"; do
        trial="$out/$recipe-mb$batch"
        if "${launch[@]}" "$trainer" train "${inputs[@]}" --recipe "$recipe" "$@" \
            --batch "$batch" --max-steps 10 --skip-initial-eval --save-every 1000 \
            --output "$trial" > "$trial.log" 2>&1; then
            trials+=("$trial")
        elif grep -qi 'CUDA out of memory' "$trial.log"; then
            echo "Out of GPU memory at $trial, stopping this sweep" >&2
            break
        else
            tail -40 "$trial.log" >&2
            return 1
        fi
    done
    python "$trainer" choose-batch --recipe "$recipe" --target-gpus 8 \
        --max-memory-gib 70 --skip-steps 3 "${trials[@]}"
}

mb1=$(probe_recipe stage1 --reader-streams pooled --reader-dropout 0.1)
s1="$out/stage1-mb$mb1"
mb2=$(probe_recipe stage2-replay-pooled --init "$s1")
s2="$out/stage2-replay-pooled-mb$mb2"
mb3=$(probe_recipe stage3 --init "$s2")
s3="$out/stage3-mb$mb3"
pv4=$(probe_recipe personalization-pv4 --init "$s3")
pmv2=$(probe_recipe personalization-pmv2 --init "$s3")

# Time the real generation budgets on training rows. Reserve test outputs
# for the selected readers. Exercise the real choice scorer on this sample.
generate=("${launch[@]}" "$scripts/gemma_soft_eval.py" generate "${inputs[@]}"
    --candidate "$s3" --output "$out/eval-sample" --split train)
"${generate[@]}" --first 64
"${generate[@]}" --benchmarks factkg --arms soft-noise --first 64
"${generate[@]}" --benchmarks enwiki --arms soft --first 32
python "$scripts/gemma_soft_eval.py" score --output "$out/eval-sample" \
    --data-root "$out/data" --scorer-device cuda --resamples 100

python "$trainer" project-time --run "stage1=$s1" --run "stage2-replay=$s2" --run "stage3=$s3" \
    --run "personalization-pv4=$out/personalization-pv4-mb$pv4" \
    --run "personalization-pmv2=$out/personalization-pmv2-mb$pmv2" \
    --precompute-store "$out/store" --eval-sample "$out/eval-sample" \
    --target-gpus 2 8 --skip-steps 3 --output "$out/projection.json"
printf '%s %s %s %s %s\n' "$mb1" "$mb2" "$mb3" "$pv4" "$pmv2" > "$out/batches.txt"
