"""Convert DriveVLA's relative actions to absolute (x, y, heading) poses."""
import argparse
import json
from pathlib import Path

import numpy as np
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from navsim.agents.emu_vla_agent import EmuVLAAgent
from navsim.common.dataclasses import SensorConfig
from navsim.common.dataloader import SceneLoader
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

CONFIG_DIR = '/opt/drivevla/inference/navsim/navsim/navsim/planning/script/config/pdm_scoring'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tokens', type=Path, required=True)
    p.add_argument('--actions', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    tokens = json.loads(args.tokens.read_text())

    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name='default_run_pdm_score', overrides=[
            'train_test_split=navtest', 'worker=sequential'])
    scene_filter = instantiate(cfg.train_test_split.scene_filter)
    scene_filter.tokens = tokens
    loader = SceneLoader(data_path=Path(cfg.navsim_log_path), sensor_blobs_path=Path(cfg.sensor_blobs_path),
                         scene_filter=scene_filter, sensor_config=SensorConfig.build_no_sensors())
    agent = EmuVLAAgent(trajectory_sampling=TrajectorySampling(time_horizon=4, interval_length=0.5),
                        experiment_path=str(args.actions), anchor_based=False)
    for token in tokens:
        # Upstream names its output after the current frame, not the scene.
        frame = loader.get_scene_from_token(token).frames[3].token
        action = np.array(json.loads((args.actions / f'{frame}.json').read_text())['action'])
        if action.shape != (8, 3):
            raise ValueError(f'Expected 8 actions for {token}, got {action.shape}')
        poses = agent.convert_relative_to_absolute_se2_trajectory(action)
        (args.output / f'{token}.json').write_text(json.dumps(np.asarray(poses).tolist()))


if __name__ == '__main__':
    main()
