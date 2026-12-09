"""Separate portable source/configuration paths from author-held experiment inputs."""
from pathlib import Path
import json
import os

CODE_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get('PAPER_DATA_ROOT', CODE_ROOT / 'artifacts')).expanduser().resolve()
_SOURCE_ROOTS = {'configs', 'scripts', 'src', 'vendor', '.tools', 'analysis', 'tests'}

def path(relative):
    """Resolve a historical logical path without requiring the thesis checkout."""
    value = Path(relative)
    if value.is_absolute():
        return value
    return (CODE_ROOT if value.parts and value.parts[0] in _SOURCE_ROOTS else DATA_ROOT) / value

def relative(value):
    """Keep original logical paths in receipts while moving the artifact root."""
    value = Path(value).resolve()
    for root in (DATA_ROOT, CODE_ROOT):
        try:
            return value.relative_to(root)
        except ValueError:
            pass
    raise ValueError(f'Path is outside the code and artifact directories: {value}')

def config(name):
    return CODE_ROOT / 'configs' / name

def read_json(value):
    return json.loads(Path(value).read_text())
