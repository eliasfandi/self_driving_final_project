# INT8 quantization of driving VLA models

ROB 535 final project, Team 18: Akash Sarada, Ashrith Edukulla, Colin Fuelberth, Elias Fandi.

We quantize three vision-language-action driving models to INT8 and measure what it does to
planning quality, memory and inference time. Each model is only compared with its own
unquantized version, on the same 100 scenes of NAVSIM v2 navtest and the same GPU (A40).

| Model | Precision | EPDMS | Median latency | Peak memory (allocated) |
|---|---|---|---|---|
| [ReCogDrive](https://github.com/xiaomi-research/recogdrive) | BF16 | 82.2 | 462 ms | 5.49 GB |
| | INT8 | 83.6 | 427 ms | 3.89 GB |
| [DriveVLA-W0](https://github.com/BraveGroup/DriveVLA-W0) | BF16 | 84.7 | 2795 ms | 18.54 GB |
| | INT8 | 82.1 | 2064 ms | 11.58 GB |
| [AutoVLA](https://github.com/ucla-mobility/AutoVLA) | BF16 | 90.3 | 2428 ms | 8.29 GB |
| | INT8 | 73.4 | 3746 ms | 4.82 GB |

The unquantized runs are called `fp16` in the code and in folder names, but all three VLMs load
as bfloat16.

The EPDMS values on our poster were 5 to 6 points lower for every run. They came from the
devkit's per-scene `pdm_score` column, which is computed before the human-penalty filter. The
values here use the filtered sub-scores, like the official NAVSIM v2 script does. Both are in
`results/comparison.csv`.

## Layout

    recogdrive/ autovla/ drivevla/   Dockerfile and runner for each model
    great_lakes/                     quantization, timing, scoring and Slurm scripts
    analysis/                        statistics and figures for the report
    results/                         predicted trajectories and scores for every run
    tests/                           unit tests

The main files are `great_lakes/quantize.py` (which layers become INT8),
`great_lakes/a40_w8a8.py` (the fused INT8 kernel), `great_lakes/metrics.py` (the timed loop) and
`great_lakes/score_epdms.py` (NAVSIM v2 scoring).

## Reproducing the tables and figures

This only needs the files in `results/`, no GPU:

    pip install -r analysis/requirements.txt
    python great_lakes/aggregate.py results     # rewrites results/comparison.csv
    python analysis/stats.py
    python analysis/figures.py

## Reproducing the runs

Build the images on a machine with Docker:

    docker build -t rob535-recogdrive recogdrive
    docker build -t rob535-autovla autovla
    docker build -t rob535-drivevla drivevla
    docker build -t rob535-navsim-v2 -f great_lakes/Dockerfile.score great_lakes

We ran everything on Great Lakes, which uses Singularity instead of Docker. See
[great_lakes/README.md](great_lakes/README.md) for the job scripts. The test split of OpenScene,
the nuPlan maps and the three checkpoints are downloaded by the scripts and take a lot of disk space.

## Tests

`python -m unittest discover tests` needs `torch==2.4.0` and `torchao==0.5.0`, and runs on a CPU.
