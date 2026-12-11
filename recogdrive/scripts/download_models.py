"""Download the ReCogDrive VLM and planner, and record which revisions we got."""
import json
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

root = Path('/models/recogdrive')
manifest = {}
for repo, directory in [('owl10/ReCogDrive-VLM-2B', 'vlm'),
                         ('owl10/ReCogDrive-2B-RL', 'planner')]:
    revision = HfApi().model_info(repo).sha
    snapshot_download(repo, revision=revision, local_dir=root / directory)
    manifest[repo] = revision
(root / 'revisions.json').write_text(json.dumps(manifest, indent=2))
print(json.dumps(manifest, indent=2))
