# Running on Great Lakes

Submit everything from the repo root. GPU jobs run on an A40 (`spgpu`), the rest on `standard`.
The account and paths are set in `sbatch/env.sh`. Data, checkpoints, images and results go to
scratch; set `WORK` to put them somewhere else.

The images are private on ghcr.io, so log in once with a token that has `read:packages`:

    module load singularity
    singularity registry login -u eliasfandi docker://ghcr.io

## Setup (once)

    sbatch great_lakes/sbatch/pull.sbatch recogdrive       # also autovla, drivevla, navsim-v2
    sbatch great_lakes/sbatch/download.sbatch recogdrive   # also autovla, drivevla
    sbatch great_lakes/sbatch/cache.sbatch                 # NAVSIM v2 metric cache

`tokens.json` holds the 100 scenes, drawn once from navtest with seed 0 by `freeze_tokens.py`.

## Runs

    sbatch great_lakes/sbatch/evaluate.sbatch recogdrive fp16
    sbatch great_lakes/sbatch/evaluate.sbatch recogdrive int8
    sbatch great_lakes/sbatch/score.sbatch recogdrive fp16
    sbatch great_lakes/sbatch/score.sbatch recogdrive int8

Same for `autovla` and `drivevla`. Add a number at the end (`... int8 10`) to run only the first
scenes. An existing output folder is never overwritten, so move it away before repeating a run.
Once all six are scored, `python3 great_lakes/aggregate.py RESULTS_DIR` makes the table.

## Quantization

TorchAO dynamic W8A8: one weight scale per output channel, one activation scale per row, computed
at runtime, so no calibration data. Only the linear layers of the VLM are converted. Embeddings,
`lm_head`, the vision patch convolutions and the action heads of ReCogDrive and DriveVLA stay in
their original type.

INT8 runs use our Triton kernel (`a40_w8a8.py`), which does the quantize, INT8 multiply and
rescale in one step. `INT8_IMPL=eager sbatch ...` switches to plain TorchAO, which gives nearly
the same trajectories but is much slower than BF16.

## Measurement

- One cycle goes from loaded sensor data to a trajectory, batch size 1, after 5 warm-up cycles.
  For DriveVLA-W0 it is one iteration of the upstream data loader.
- AutoVLA stops generating after its 10th action token. Without that the INT8 model often keeps
  going until the length limit.
- AutoVLA predicts 5 s; only the first 4 s are scored.
- Extended comfort needs a previous planning frame, so it is left out of this one-stage EPDMS.

`pycompat/` has small shims for packages that do not import or install on the cluster.
