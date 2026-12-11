"""Load the per-scene results of a run."""
import csv
import json
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / 'results'
MODELS = {'recogdrive': 'ReCogDrive', 'drivevla': 'DriveVLA-W0', 'autovla': 'AutoVLA'}
SUBSCORES = ['no_at_fault_collisions', 'drivable_area_compliance', 'driving_direction_compliance',
             'traffic_light_compliance', 'ego_progress', 'time_to_collision_within_bound',
             'lane_keeping', 'history_comfort']
FAST = 3.0  # AutoVLA INT8 cycles are either well below or well above 3 s


def read_csv(path):
    with open(path) as f:
        return {row['token']: row for row in csv.DictReader(f)}


class Run:
    """One model and precision. All arrays follow the order of tokens.json."""

    def __init__(self, name):
        folder = RESULTS / name
        self.tokens = json.loads((folder / 'tokens.json').read_text())
        timing = read_csv(folder / 'scores.csv')
        scores = read_csv(folder / 'epdms_scores.csv')

        def column(table, key):
            return np.array([float(table[t][key]) for t in self.tokens])

        self.latency = column(timing, 'latency_s')
        self.epdms = column(scores, 'epdms')
        self.unfiltered = column(scores, 'unfiltered_score')
        self.sub = {k: column(scores, k) for k in SUBSCORES}
        # AutoVLA predicts 10 poses, the other two 8. Only the first 8 are scored.
        self.poses = np.array([json.loads((folder / f'{t}.json').read_text())[:8]
                               for t in self.tokens])

    def path_length(self):
        xy = np.concatenate([np.zeros((len(self.poses), 1, 2)), self.poses[:, :, :2]], axis=1)
        return np.linalg.norm(np.diff(xy, axis=1), axis=2).sum(axis=1)


def displacement(a, b):
    """Mean distance between the poses of two runs, per scene."""
    return np.linalg.norm(a.poses[:, :, :2] - b.poses[:, :, :2], axis=2).mean(axis=1)
