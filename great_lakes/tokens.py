"""The fixed list of navtest scenes that every model runs on."""
import json
from pathlib import Path

DEFAULT_PATH = Path(__file__).with_name('tokens.json')


def load_tokens(path=DEFAULT_PATH, limit=None):
    tokens = json.loads(Path(path).read_text())['tokens']
    if limit is not None:
        if not 1 <= limit <= len(tokens):
            raise ValueError(f'--limit must be between 1 and {len(tokens)}')
        tokens = tokens[:limit]
    return tokens
