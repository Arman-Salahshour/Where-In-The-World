#!/bin/bash
# Queue one training job per train size in constants.TRAIN_SIZES for one model.
#
#   scripts/location/model/submit_data_study.sh country_classifier [training options]
#
# Run it from the repo root with the venv active. It submits scripts/location/model/train_<model>.sbatch
# once per size, writes each run to output/location/<model>/size_<n>/ and tags it size_<n> in the
# run log. The memory request grows with the size (4 copies of n embeddings with 512 floats, plus 8 GB).

set -euo pipefail

model=${1:?usage: submit_data_study.sh <model> [training options]}
shift
job="scripts/location/model/train_${model}.sbatch"
[ -f "$job" ] || { echo "missing $job" >&2; exit 1; }

sizes=$(PYTHONPATH=src python -c "import g07.constants as C; print(*C.TRAIN_SIZES)")
for n in $sizes; do
    mem_gb=$(( n * 512 * 4 * 4 / 1000000000 + 8 ))
    sbatch --job-name="${model}_${n}" --mem="${mem_gb}G" --export=ALL,N_TRAIN="$n" "$job" \
        --output-dir "output/location/${model}/size_${n}" --tag "size_${n}" "$@"
done