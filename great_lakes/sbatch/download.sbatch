#!/bin/bash
#SBATCH --job-name=download
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
# usage: sbatch great_lakes/sbatch/download.sbatch recogdrive|autovla|drivevla
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/great_lakes/sbatch/env.sh"
model=$1
run_in "$model" python /app/scripts/pipeline.py download-models
run_in "$model" bash /app/scripts/download_data.sh
