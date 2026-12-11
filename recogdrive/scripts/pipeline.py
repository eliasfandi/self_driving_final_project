"""Run ReCogDrive on the shared navtest scenes and record latency and memory."""
import argparse
import gc
import json
import os
import random
import subprocess
import sys
from pathlib import Path

REVISION = '5831ee83c7a6a40bf6919715b96b0e9ba2b48335'
REPO = Path('/opt/recogdrive')
VLM = Path('/models/recogdrive/vlm')
CHECKPOINT = Path('/models/recogdrive/planner/ReCogDrive_Diffusion_Planner_2B_RL.ckpt')
SHARED = os.environ.get('GREAT_LAKES_ROOT', '/opt/great_lakes')


def hide_torchao_from_transformers():
    # transformers 4.51.2 imports Int4WeightOnlyConfig whenever torchao is
    # installed, but torchao 0.5.0 does not have it. We call torchao directly,
    # so transformers doesn't need to know about it.
    from transformers.utils import import_utils
    import_utils._torchao_available = False


def load_planner(agent):
    """Load the planner weights, checking that every action-head tensor matches."""
    import torch
    state = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)['state_dict']
    state = {k.removeprefix('agent.'): v for k, v in state.items()}
    expected = {k: v for k, v in agent.state_dict().items() if k.startswith('action_head.')}
    bad = [k for k, v in expected.items() if k not in state or state[k].shape != v.shape]
    if bad or not expected:
        raise RuntimeError(f'Planner checkpoint does not match the model: {bad[:10]}')
    agent.load_state_dict({k: state[k] for k in expected}, strict=False)


def evaluate(args):
    hide_torchao_from_transformers()  # has to run before anything imports modeling_utils
    import numpy as np
    import torch
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from navsim.common.dataclasses import SensorConfig
    from navsim.common.dataloader import SceneLoader

    sys.path.insert(0, SHARED)
    import metrics
    import quantize
    from tokens import load_tokens

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    tokens = load_tokens(args.tokens, args.limit)
    args.output.mkdir(parents=True)
    (args.output / 'tokens.json').write_text(json.dumps(tokens, indent=2))

    config_dir = REPO / 'navsim/planning/script/config/pdm_scoring'
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        cfg = compose(config_name='default_run_pdm_score', overrides=[
            'train_test_split=navtest', 'agent=recogdrive_agent', 'worker=sequential',
            'experiment_name=int8', 'agent.cache_hidden_state=false',
            f'agent.vlm_path={VLM}', 'agent.grpo=false'])
    agent = instantiate(cfg.agent)
    load_planner(agent)
    agent.eval()

    scene_filter = instantiate(cfg.train_test_split.scene_filter)
    scene_filter.tokens = tokens
    # ReCogDrive only looks at the front camera, so the other sensors stay off.
    sensors = SensorConfig(cam_f0=True, cam_l0=False, cam_l1=False, cam_l2=False,
                           cam_r0=False, cam_r1=False, cam_r2=False, cam_b0=False,
                           lidar_pc=False)
    loader = SceneLoader(data_path=Path(cfg.navsim_log_path),
                         sensor_blobs_path=Path(cfg.sensor_blobs_path),
                         scene_filter=scene_filter, sensor_config=sensors, load_image_path=True)
    load = loader.get_agent_input_from_token

    def compute(inputs):
        with torch.inference_mode():
            return np.asarray(agent.compute_trajectory(inputs).poses)

    compute(load(tokens[0]))  # the VLM is loaded on the first call
    if args.precision == 'int8':
        quantize.quantize_vlm(agent.backbone)
    gc.collect()
    torch.cuda.empty_cache()
    rows, warmup = metrics.run_scenes(tokens, load, compute, args.output)
    metrics.write_summary(args.output, rows, warmup, quantize.weight_report(agent.backbone),
                          'recogdrive', args.precision, args.seed, REVISION)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['download-models', 'evaluate'])
    p.add_argument('--precision', choices=['fp16', 'int8'], default='fp16')
    p.add_argument('--limit', type=int, default=None, help='only run the first N scenes')
    p.add_argument('--tokens', type=Path, default=Path(SHARED) / 'tokens.json')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--output', type=Path, default=Path('/results/recogdrive'))
    args = p.parse_args()
    if args.command == 'download-models':
        subprocess.run([sys.executable, '/app/scripts/download_models.py'], check=True)
    else:
        evaluate(args)


if __name__ == '__main__':
    main()
