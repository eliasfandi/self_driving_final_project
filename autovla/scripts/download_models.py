"""Download the merged AutoVLA NAVSIM checkpoint and the Qwen2.5-VL-3B init."""
import json
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

root = Path('/models/autovla')
api = HfApi()
manifest = {}
vlm_repo = 'Qwen/Qwen2.5-VL-3B-Instruct'
vlm_rev = api.model_info(vlm_repo).sha
snapshot_download(vlm_repo, revision=vlm_rev, local_dir=root / 'vlm')
manifest[vlm_repo] = vlm_rev

ckpt_repo = 'Zewei-Zhou/AutoVLA'
ckpt_rev = api.model_info(ckpt_repo).sha
snapshot_download(ckpt_repo, revision=ckpt_rev, allow_patterns=['AutoVLA_PDMS_89.ckpt'],
                  local_dir=root / 'planner')
manifest[ckpt_repo] = ckpt_rev
(root / 'revisions.json').write_text(json.dumps(manifest, indent=2))
print(json.dumps(manifest, indent=2))
