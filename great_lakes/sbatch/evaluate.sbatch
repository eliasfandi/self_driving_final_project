#!/bin/bash
#SBATCH --job-name=evaluate
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
# usage: sbatch great_lakes/sbatch/evaluate.sbatch MODEL fp16|int8 [LIMIT]
# With a LIMIT only the first scenes run and the output goes to MODEL-PRECISION-nLIMIT.
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/great_lakes/sbatch/env.sh"
model=$1
precision=$2
name="${model}-${precision}${3:+-n$3}"
export GL_GPU=1
if [[ "$model" == autovla ]]; then
  run_in autovla python /app/scripts/pipeline.py preprocess ${3:+--limit "$3"}
fi
run_in "$model" python /app/scripts/pipeline.py evaluate \
  --precision "$precision" ${3:+--limit "$3"} --output "/results/${name}"
