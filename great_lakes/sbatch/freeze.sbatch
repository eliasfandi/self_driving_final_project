#!/bin/bash
#SBATCH --job-name=freeze
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
# Samples great_lakes/tokens.json. The list we used is already committed, so this
# is only needed to draw a different set of scenes.
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/great_lakes/sbatch/env.sh"
run_in navsim-v2 python3 /opt/great_lakes/freeze_tokens.py
