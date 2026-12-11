#!/bin/bash
#SBATCH --job-name=metric-cache
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
# Builds the NAVSIM v2 metric cache for the scenes in tokens.json.
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/great_lakes/sbatch/env.sh"
tokens=$(python3 -c 'import json, sys; print(",".join(json.load(open(sys.argv[1]))["tokens"]))' \
  "${REPO}/great_lakes/tokens.json")
run_in navsim-v2 python3 /opt/navsim/navsim/planning/script/run_metric_caching.py \
  train_test_split=navtest worker=sequential \
  "train_test_split.scene_filter.tokens=[${tokens}]" \
  metric_cache_path=/results/navsim_v2_metric_cache
