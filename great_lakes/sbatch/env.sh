# Paths and helpers shared by the batch scripts. Submit jobs from the repo root.
REPO="$SLURM_SUBMIT_DIR"
ACCOUNT=rob535_navarch565_f26_class
REGISTRY=docker://ghcr.io/eliasfandi

# Home is capped at 80 GB, so everything large goes to scratch.
WORK="${WORK:-/scratch/${ACCOUNT}_root/${ACCOUNT}/${USER}/535}"
DATA="${WORK}/data"
MODELS="${WORK}/models"
RESULTS="${WORK}/results"
IMAGES="${WORK}/images"
export APPTAINER_CACHEDIR="${IMAGES}/cache" SINGULARITY_CACHEDIR="${IMAGES}/cache"
export HF_HOME="${WORK}/hf-home"
mkdir -p "$DATA" "$MODELS" "$RESULTS" "$APPTAINER_CACHEDIR" "$HF_HOME"

# The module only provides `singularity`.
module load singularity
command -v apptainer >/dev/null || apptainer() { singularity "$@"; }

# run_in IMAGE command... runs a command in one of our containers. The repo is
# mounted over the copies baked into the image, so code changes need no rebuild.
run_in() {
  local image=$1
  shift
  local opts=()
  if [[ "${GL_GPU:-0}" == 1 ]]; then
    opts+=(--nv)
  fi
  if [[ "$image" == navsim-v2 ]]; then
    opts+=(--env NAVSIM_DEVKIT_ROOT=/opt/navsim)
  else
    opts+=(--bind "${REPO}/${image}/scripts:/app/scripts")
  fi
  apptainer exec --writable-tmpfs "${opts[@]}" \
    --bind "${DATA}:/data,${MODELS}:/models,${RESULTS}:/results" \
    --bind "${REPO}/great_lakes:/opt/great_lakes" \
    --env GREAT_LAKES_INT8_IMPL="${INT8_IMPL:-a40_triton}" \
    --env OPENSCENE_DATA_ROOT=/data \
    --env NAVSIM_EXP_ROOT=/results \
    --env NUPLAN_MAPS_ROOT=/data/maps \
    --env NUPLAN_MAP_VERSION=nuplan-maps-v1.0 \
    --env OMEGACONF_MAX_YAML_EXPANDED_NODES=none \
    "${IMAGES}/${image}.sif" bash /opt/great_lakes/pycompat/run.sh "$@"
}
