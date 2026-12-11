# Results

Six runs, 100 scenes each, on an A40. Each folder has:

- `<token>.json`: predicted poses (x, y, heading) in the ego frame, one every 0.5 s
- `scores.csv`: latency and memory per scene
- `epdms_scores.csv`: EPDMS and its sub-scores per scene. `epdms` uses the sub-scores after the
  human-penalty filter (official definition), `unfiltered_score` is the devkit's value from
  before the filter, which is what our poster showed
- `summary.json`, `epdms_summary.json`: averages
- `tokens.json`: the scenes

`comparison.csv` is written by `great_lakes/aggregate.py`.

`ablation/` has runs that are not in the main table:

- `*-int8-eager/`: same INT8 weights with plain TorchAO instead of our kernel. The AutoVLA run is
  also from before we stopped decoding at the 10th action.
- `early_runs_nov29.csv`: averages from our first INT8 layer, before we moved to TorchAO. Most
  AutoVLA language-model layers kept floating-point activations in that version. Its DriveVLA
  INT8 row is invalid because the checkpoint did not load correctly. Scores are unfiltered.
