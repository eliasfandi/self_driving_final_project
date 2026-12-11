"""Download the DriveVLA-W0 planner, its VLM, the FAST tokenizer and the test VQ codes."""
import json
import zipfile
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

root = Path('/models')
api = HfApi()
manifest = {}

repo = 'liyingyan/DriveVLA-W0'
revision = api.model_info(repo).sha
local = root / 'drivevla'
# Files in the repo root don't match the patterns, so those are fetched by name below.
snapshot_download(
    repo, revision=revision, local_dir=local,
    allow_patterns=[
        'Emu3_Flow_Matching_Action_Expert_PDMS_87.2/*',
        'Emu3_Flow_Matching_Action_Expert_PDMS_87.2/**',
        'Emu3_NuPlan_Pretrain_Cktps/*',
        'Emu3_NuPlan_Pretrain_Cktps/**',
    ],
    ignore_patterns=['**/json_output/**', '**/runs/**', '**/wandb/**'],
)
for name in (
    'navsim_emu_vla_256_144_test_pre_1s.pkl',
    'test_vq_codes.zip',
    'Emu3_NuPlan_Pretrain_Cktps/config.json',
    'Emu3_NuPlan_Pretrain_Cktps/generation_config.json',
    'Emu3_NuPlan_Pretrain_Cktps/tokenizer_config.json',
    'Emu3_NuPlan_Pretrain_Cktps/special_tokens_map.json',
    'Emu3_NuPlan_Pretrain_Cktps/emu3.tiktoken',
    'Emu3_NuPlan_Pretrain_Cktps/emu3_vision_tokens.txt',
    'Emu3_NuPlan_Pretrain_Cktps/model.safetensors.index.json',
):
    hf_hub_download(repo, name, revision=revision, local_dir=local)


def _real_weight(path):
    if not path.is_file() or path.stat().st_size < 1_000_000:
        return False
    with path.open('rb') as handle:
        return not handle.read(40).startswith(b'version https://git-lfs.github.com')


# Some weight shards were missing after snapshot_download, so fetch those again.
for folder in (
    'Emu3_Flow_Matching_Action_Expert_PDMS_87.2',
    'Emu3_NuPlan_Pretrain_Cktps',
):
    index = local / folder / 'model.safetensors.index.json'
    weight_map = json.loads(index.read_text()).get('weight_map', {})
    for shard in sorted(set(weight_map.values())):
        dest = local / folder / shard
        if _real_weight(dest):
            print(f'have {folder}/{shard} ({dest.stat().st_size} bytes)')
            continue
        if dest.exists():
            dest.unlink()
        print(f'fetching {folder}/{shard}')
        hf_hub_download(repo, f'{folder}/{shard}', revision=revision, local_dir=local)
        if not _real_weight(dest):
            raise RuntimeError(f'{dest} is missing or not a weight file after download')
manifest[repo] = revision

fast = 'physical-intelligence/fast'
fast_rev = api.model_info(fast).sha
snapshot_download(fast, revision=fast_rev, local_dir=root / 'fast')
manifest[fast] = fast_rev

archive = root / 'drivevla/test_vq_codes.zip'
extracted = root / 'data/navsim/processed_data/test_vq_codes_256_144'
if not extracted.is_dir():
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(root)
(root / 'revisions.json').write_text(json.dumps(manifest, indent=2))
print(json.dumps(manifest, indent=2))
