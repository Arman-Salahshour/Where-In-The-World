#!/bin/bash
# Queue one training job per train size in constants.TRAIN_SIZES for one model.
#
#   module load Python/3.11.5-GCCcore-13.2.0
#   scripts/location/model/submit_data_study.sh country_classifier [training options]
#
# Run it from the repo root. It submits scripts/location/model/train_<model>.sbatch once per size
# and writes each run to $OUTPUT_DIR/location/<model>/data_study/size_<n>/. Afterwards
# collect_data_study.py puts the runs into one data_study.csv.
# The memory request grows with the size (4 copies of n embeddings with 512 floats, plus 8 GB).
set -euo pipefail

model=${1:?usage: submit_data_study.sh <model> [training options]}
shift
job="scripts/location/model/train_${model}.sbatch"
[ -f "$job" ] || { echo "missing $job" >&2; exit 1; }
export OUTPUT_DIR="${OUTPUT_DIR:-/fp/projects01/ec674/jannikr/large/output}"

sizes=$(.venv/bin/python -c "import g07.constants as C; print(*C.TRAIN_SIZES)")
for n in $sizes; do
    mem_gb=$(( n * 512 * 4 * 4 / 1000000000 + 8 ))
    sbatch --job-name="g07-${model}-${n}" --mem="${mem_gb}G" --export=ALL,N_TRAIN="$n" "$job" \
        --output-dir "$OUTPUT_DIR/location/${model}/data_study/size_${n}" "$@"
done