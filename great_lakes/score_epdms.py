"""Score saved trajectories with the NAVSIM v2 devkit (one-stage navtest)."""
import argparse
import json
import os
import traceback
from pathlib import Path

import numpy as np
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from navsim.common.dataclasses import Trajectory
from navsim.common.dataloader import MetricCacheLoader
from navsim.evaluate.pdm_score import pdm_score

from epdms import SUBSCORES, epdms, summarize, write_csv


def load_poses(path):
    """First 8 poses (4 s at 2 Hz). AutoVLA plans 10, the devkit scores 8."""
    poses = np.array(json.loads(path.read_text()), dtype=np.float32)
    if poses.ndim != 2 or poses.shape[0] < 8 or poses.shape[1] != 3:
        raise ValueError(f'Expected at least 8 (x, y, heading) poses, got {poses.shape}')
    return poses[:8]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True, help='output directory of an evaluate job')
    p.add_argument('--cache', type=Path, required=True, help='NAVSIM v2 metric cache')
    args = p.parse_args()

    config_dir = Path(os.environ['NAVSIM_DEVKIT_ROOT']) / 'navsim/planning/script/config/pdm_scoring'
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        cfg = compose(config_name='default_run_pdm_score', overrides=[
            'train_test_split=navtest', 'worker=sequential',
            f'metric_cache_path={args.cache}', 'experiment_name=epdms'])
    simulator = instantiate(cfg.simulator)
    scorer = instantiate(cfg.scorer)
    policy = instantiate(cfg.traffic_agents_policy.reactive, simulator.proposal_sampling)
    cache = MetricCacheLoader(args.cache)

    rows = []
    for token in json.loads((args.run / 'tokens.json').read_text()):
        row = {'token': token, 'valid': False}
        try:
            result, _ = pdm_score(
                metric_cache=cache.get_from_token(token),
                model_trajectory=Trajectory(load_poses(args.run / f'{token}.json')),
                future_sampling=simulator.proposal_sampling,
                simulator=simulator,
                scorer=scorer,
                traffic_agents_policy=policy,
            )
            row.update({name: float(result.iloc[0][name]) for name in SUBSCORES})
            row['epdms'] = epdms(row)
            row['unfiltered_score'] = 100 * float(result.iloc[0]['pdm_score'])
            row['valid'] = True
        except Exception:
            row['error'] = traceback.format_exc()
        rows.append(row)
    write_csv(args.run / 'epdms_scores.csv', rows)
    summary = summarize(rows)
    (args.run / 'epdms_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    if summary['failed']:
        raise SystemExit(f"{summary['failed']} scenes could not be scored, see epdms_scores.csv")


if __name__ == '__main__':
    main()
