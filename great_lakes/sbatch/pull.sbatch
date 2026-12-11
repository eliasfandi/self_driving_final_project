#!/bin/bash
#SBATCH --job-name=pull
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
# usage: sbatch great_lakes/sbatch/pull.sbatch recogdrive|autovla|drivevla|navsim-v2
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/great_lakes/sbatch/env.sh"
apptainer pull "${IMAGES}/$1.sif" "${REGISTRY}/rob535-$1:latest"
