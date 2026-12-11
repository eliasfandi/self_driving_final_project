#!/bin/bash
#SBATCH --job-name=score
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
# usage: sbatch great_lakes/sbatch/score.sbatch MODEL fp16|int8 [LIMIT]
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/great_lakes/sbatch/env.sh"
run_in navsim-v2 python3 /opt/great_lakes/score_epdms.py \
  --run "/results/$1-$2${3:+-n$3}" --cache /results/navsim_v2_metric_cache
