"""Run DriveVLA-W0 on the shared navtest scenes and record latency and memory."""
import argparse
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
from pathlib import Path

REVISION = 'a55766ce46ee55d9035b93816e57b8d933166482'
REPO = Path('/opt/drivevla')
NAVSIM = REPO / 'inference/navsim/navsim'
NAVSIM_PYTHON = '/opt/conda/envs/navsim/bin/python'
MODEL_ROOT = Path('/models/drivevla')
PLANNER = MODEL_ROOT / 'Emu3_Flow_Matching_Action_Expert_PDMS_87.2'
VLM = MODEL_ROOT / 'Emu3_NuPlan_Pretrain_Cktps'
TEST_PICKLE = MODEL_ROOT / 'navsim_emu_vla_256_144_test_pre_1s.pkl'
NORM_STATS = REPO / 'configs/normalizer_navsim_trainval/norm_stats.json'
NAVTEST_YAML = NAVSIM / 'navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml'
SHARED = os.environ.get('GREAT_LAKES_ROOT', '/opt/great_lakes')


def pip_install(python, target, *packages):
    target.mkdir(parents=True, exist_ok=True)
    subprocess.run([python, '-m', 'pip', 'install', '--target', str(target), *packages], check=True)


def inference_pythonpath():
    # The Emu3 modeling code needs scipy, which is missing from our image. The
    # image is read-only on the cluster, so install it next to the weights.
    deps = MODEL_ROOT / 'pydeps'
    if not (deps / 'scipy').is_dir():
        pip_install(sys.executable, deps, 'scipy')
        shutil.rmtree(deps / 'numpy', ignore_errors=True)  # would shadow the image's numpy
    return ':'.join([str(deps), str(REPO), str(REPO / 'reference/Emu3'), SHARED])


def navsim_pythonpath():
    # Same problem for the NAVSIM environment. nuPlan imports a few packages that
    # its requirements don't list, so retry until the imports work.
    deps = MODEL_ROOT / 'navsim-pydeps'
    path = f'{deps}:{NAVSIM}'
    pip_install(NAVSIM_PYTHON, deps, 'aioboto3', 'boto3', 'retry', 'requests', 'cachetools')
    check = ('from navsim.common.dataloader import SceneLoader\n'
             'from navsim.agents.emu_vla_agent import EmuVLAAgent\n')
    for _ in range(6):
        result = subprocess.run([NAVSIM_PYTHON, '-c', check], env={**os.environ, 'PYTHONPATH': path},
                                capture_output=True, text=True)
        if result.returncode == 0:
            return path
        missing = re.findall(r"No module named '([\w]+)", result.stderr)
        if not missing:
            break
        pip_install(NAVSIM_PYTHON, deps, missing[-1])
    raise RuntimeError(f'NAVSIM does not import:\n{result.stderr}')


def write_subset(tokens, work):
    """Cut the released test pickle and token list down to the given scenes."""
    import yaml
    with TEST_PICKLE.open('rb') as f:
        rows = pickle.load(f)
    spec = yaml.safe_load(NAVTEST_YAML.read_text())
    # Pickle rows are in the same order as the tokens in navtest.yaml.
    if len(rows) != len(spec['tokens']):
        raise RuntimeError(f"{len(rows)} pickle rows for {len(spec['tokens'])} navtest tokens")
    index = {token: i for i, token in enumerate(spec['tokens'])}
    work.mkdir()
    with (work / 'subset.pkl').open('wb') as f:
        pickle.dump([rows[index[token]] for token in tokens], f)
    spec['tokens'] = tokens
    (work / 'subset.yaml').write_text(yaml.safe_dump(spec))


def evaluate(args):
    import numpy as np

    sys.path.insert(0, SHARED)
    import metrics
    from tokens import load_tokens

    tokens = load_tokens(args.tokens, args.limit)
    navsim_path = navsim_pythonpath()
    Path('/data/sensor_blobs/test').mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True)
    (args.output / 'tokens.json').write_text(json.dumps(tokens, indent=2))

    # The warmup cycles are extra copies of the first scene at the front.
    work = args.output / 'work'
    write_subset([tokens[0]] * metrics.WARMUP_CYCLES + tokens, work)
    actions = args.output / 'trajectories'
    actions.mkdir()
    cycles_path = work / 'cycles.json'
    subprocess.run([
        'torchrun', '--nproc_per_node=1', f'{SHARED}/drivevla_launch.py',
        'inference/vla/inference_action_navsim_flow_matching_vava.py',
        '--emu_hub', str(PLANNER), '--output_dir', str(actions),
        '--test_data_pkl', str(work / 'subset.pkl'), '--num_workers', '0',
    ], check=True, cwd=REPO, env={
        **os.environ,
        'PYTHONPATH': inference_pythonpath(),
        'DRIVEVLA_ROOT': str(REPO),
        'VLA_ACTION_TOKENIZER': '/models/fast',
        'VLA_VLM_MODEL': str(VLM),
        'VLA_NORM_STATS': str(NORM_STATS),
        'VLA_TOKEN_YAML': str(work / 'subset.yaml'),
        'VLA_NUM_WORKERS': '0',
        'VLA_BATCH_SIZE': '1',
        # the pickle has the authors' absolute paths in it
        'VLA_PATH_REPLACEMENTS': '/mnt/vdb1/yingyan.li/repo/VLA:/models',
        'GREAT_LAKES_PRECISION': args.precision,
        'GREAT_LAKES_DRIVE_CHECKPOINT': str(PLANNER),
        'GREAT_LAKES_CYCLES': str(cycles_path),
    })
    subprocess.run([
        NAVSIM_PYTHON, '/app/scripts/convert_poses.py',
        '--tokens', str(args.output / 'tokens.json'),
        '--actions', str(actions), '--output', str(args.output),
    ], check=True, env={**os.environ, 'PYTHONPATH': navsim_path})

    report = json.loads(cycles_path.read_text())
    cycles = report['cycles']
    if len(cycles) != metrics.WARMUP_CYCLES + len(tokens):
        raise RuntimeError(f'Timed {len(cycles)} cycles for {len(tokens)} scenes')
    warmup = [cycle['latency_s'] for cycle in cycles[:metrics.WARMUP_CYCLES]]
    rows = []
    for token, cycle in zip(tokens, cycles[metrics.WARMUP_CYCLES:]):
        metrics.check_poses(np.array(json.loads((args.output / f'{token}.json').read_text())))
        rows.append({'token': token, 'valid': True, **cycle})
    metrics.write_csv(args.output / 'scores.csv', rows)
    metrics.write_summary(args.output, rows, warmup, report['weights'],
                          'drivevla', args.precision, None, REVISION)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['download-models', 'evaluate'])
    p.add_argument('--precision', choices=['fp16', 'int8'], default='fp16')
    p.add_argument('--limit', type=int, default=None, help='only run the first N scenes')
    p.add_argument('--tokens', type=Path, default=Path(SHARED) / 'tokens.json')
    p.add_argument('--output', type=Path, default=Path('/results/drivevla'))
    args = p.parse_args()
    if args.command == 'download-models':
        subprocess.run([sys.executable, '/app/scripts/download_models.py'], check=True)
    else:
        evaluate(args)


if __name__ == '__main__':
    main()
