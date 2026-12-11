"""Sample the navtest scenes used for every run and write tokens.json."""
import argparse
import json
import os
import random
from pathlib import Path

from tokens import DEFAULT_PATH


def navtest_tokens():
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from navsim.common.dataclasses import SensorConfig
    from navsim.common.dataloader import SceneLoader

    config_dir = Path(os.environ['NAVSIM_DEVKIT_ROOT']) / 'navsim/planning/script/config/pdm_scoring'
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        cfg = compose(config_name='default_run_pdm_score', overrides=[
            'train_test_split=navtest', 'worker=sequential'])
    loader = SceneLoader(
        synthetic_sensor_path=Path(cfg.synthetic_sensor_path),
        original_sensor_path=Path(cfg.original_sensor_path),
        data_path=Path(cfg.navsim_log_path),
        synthetic_scenes_path=Path(cfg.synthetic_scenes_path),
        scene_filter=instantiate(cfg.train_test_split.scene_filter),
        sensor_config=SensorConfig.build_no_sensors(),
    )
    return sorted(getattr(loader, 'tokens_stage_one', loader.tokens))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=DEFAULT_PATH)
    p.add_argument('--size', type=int, default=100)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    if args.output.exists():
        raise SystemExit(f'{args.output} already exists')
    population = navtest_tokens()
    payload = {
        'seed': args.seed,
        'population': len(population),
        'tokens': random.Random(args.seed).sample(population, args.size),
    }
    args.output.write_text(json.dumps(payload, indent=2) + '\n')
    print(f'Wrote {args.size} of {len(population)} navtest tokens to {args.output}')


if __name__ == '__main__':
    main()
