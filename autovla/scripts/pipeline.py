"""Run AutoVLA on the shared navtest scenes and record latency and memory."""
import argparse
import gc
import json
import os
import random
import subprocess
import sys
from pathlib import Path

REVISION = 'ba34eed74ce6729e7986592d0e66cbaca397b4fa'
REPO = Path('/opt/autovla')
VLM = Path('/models/autovla/vlm')
CHECKPOINT = Path('/models/autovla/planner/AutoVLA_PDMS_89.ckpt')
SCENE_JSON = Path('/data/autovla/navtest_json')
CONFIG_DIR = REPO / 'navsim/navsim/planning/script/config'
SHARED = os.environ.get('GREAT_LAKES_ROOT', '/opt/great_lakes')

INFERENCE_CONFIG = {
    'model': {
        'use_cot': True,
        'pretrained_model_path': str(VLM),
        'codebook_cache_path': '/opt/autovla/codebook_cache/agent_vocab.pkl',
        'train_vision_backbone': False,
        'train_lm_backbone': True,
        'trajectory': {'num_poses': 10, 'interval_length': 0.5, 'time_horizon': 5.0},
        'tokens': {'action_start_id': 151665, 'ignore_index': -100, 'assistant_id': [151644, 77091]},
        'video': {'min_pixels': 109760, 'max_pixels': 109760},
    },
    'inference': {'sample': {'max_length': 2048, 'temperature': 0.01, 'top_k': 0, 'top_p': 1.0}},
}

# The upstream preprocessor imports its Waymo dataset at startup, which needs
# TensorFlow and the Waymo SDK. We only use nuPlan, so stub that module out.
PREPROCESS_RUNNER = '''\
import runpy, sys, types
import dataset_utils.preprocessing as preprocessing
name = "dataset_utils.preprocessing.waymo_e2e_dataset"
module = types.ModuleType(name)
module.WaymoE2ECoTAnnotationDataset = type("WaymoE2ECoTAnnotationDataset", (), {})
module.DataCollator = type("DataCollator", (), {})
sys.modules[name] = module
preprocessing.waymo_e2e_dataset = module
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
'''


def preprocess(args):
    """Write the per-scene JSON files that AutoVLA takes as input."""
    import yaml
    from omegaconf import OmegaConf

    sys.path.insert(0, SHARED)
    from tokens import load_tokens
    tokens = load_tokens(args.tokens, args.limit)
    if all((SCENE_JSON / f'{token}.json').is_file() for token in tokens):
        return

    scene_filter = OmegaConf.load(CONFIG_DIR / 'common/train_test_split/scene_filter/navtest.yaml')
    scene_filter.tokens = tokens
    filter_path = Path('/tmp/autovla_scene_filter.yaml')
    OmegaConf.save(scene_filter, filter_path)

    # The preprocessor looks for ./config/<name>.yaml in its working directory.
    work = Path('/tmp/autovla-preprocess')
    config_path = work / 'config/dataset/container_navtest.yaml'
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump({
        'name': 'container-navtest-nocot',
        'pretrained_model_path': str(VLM),
        'dataset_name': 'nuplan',
        # upstream replaces "placeholder" with navsim_logs and sensor_blobs
        'dataset_path': '/data/placeholder/test',
        'scene_filter': str(filter_path),
    }))
    runner = work / 'run_preprocess.py'
    runner.write_text(PREPROCESS_RUNNER)
    SCENE_JSON.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(runner), str(REPO / 'tools/preprocessing/nocot_sample_generation.py'),
                    '--config', 'dataset/container_navtest', '--output_dir', str(SCENE_JSON),
                    '--num_workers', '2', '--seed', str(args.seed)], check=True, cwd=work)


def check_checkpoint(model):
    # In its own function so the CPU copy of the checkpoint and the references to
    # the float weights are gone before we quantize and measure memory.
    import torch
    state = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)['state_dict']
    state = {k.removeprefix('autovla.'): v for k, v in state.items()}
    current = model.state_dict()
    matched = sum(k in state and state[k].shape == v.shape for k, v in current.items())
    if matched < len(current) // 2:
        raise RuntimeError(f'Checkpoint only matches {matched} of {len(current)} tensors')


def evaluate(args):
    import numpy as np
    import torch
    import yaml
    from horizon_decode import install_horizon_decode
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    sys.path.insert(0, SHARED)
    import metrics
    import quantize
    from tokens import load_tokens

    tokens = load_tokens(args.tokens, args.limit)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True)
    (args.output / 'tokens.json').write_text(json.dumps(tokens, indent=2))

    inference_config = Path('/tmp/autovla_infer.yaml')
    inference_config.write_text(yaml.safe_dump(INFERENCE_CONFIG))
    with initialize_config_dir(config_dir=str(CONFIG_DIR / 'pdm_scoring'), version_base=None):
        cfg = compose(config_name='default_run_pdm_score', overrides=[
            'train_test_split=navtest', 'agent=autovla_agent', 'worker=sequential',
            f'agent.checkpoint_path={CHECKPOINT}', f'agent.config_path={inference_config}',
            'agent.sensor_data_path=null', 'agent.lora_conf.use_lora=false'])
    agent = instantiate(cfg.agent)
    check_checkpoint(agent.autovla)
    agent.initialize()
    install_horizon_decode(agent)

    def load(token):
        return json.loads((SCENE_JSON / f'{token}.json').read_text())

    def compute(scene):
        with torch.inference_mode():
            trajectory, _ = agent.compute_trajectory(scene)
            return np.asarray(trajectory.poses)

    compute(load(tokens[0]))
    if args.precision == 'int8':
        quantize.quantize_vlm(agent.autovla)
    gc.collect()
    torch.cuda.empty_cache()
    rows, warmup = metrics.run_scenes(tokens, load, compute, args.output)
    metrics.write_summary(args.output, rows, warmup, quantize.weight_report(agent.autovla),
                          'autovla', args.precision, args.seed, REVISION)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['download-models', 'preprocess', 'evaluate'])
    p.add_argument('--precision', choices=['fp16', 'int8'], default='fp16')
    p.add_argument('--limit', type=int, default=None, help='only run the first N scenes')
    p.add_argument('--tokens', type=Path, default=Path(SHARED) / 'tokens.json')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--output', type=Path, default=Path('/results/autovla'))
    args = p.parse_args()
    if args.command == 'download-models':
        subprocess.run([sys.executable, '/app/scripts/download_models.py'], check=True)
    elif args.command == 'preprocess':
        preprocess(args)
    else:
        evaluate(args)


if __name__ == '__main__':
    main()
