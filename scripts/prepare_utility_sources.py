"""Fetch the pinned classifier sources recorded in vendor/*/manifest.json.

Run once before classifier training. Files are verified by SHA256; this command
does not install Python packages, train a model, or read jet data.
"""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ('particle_transformer', 'weaver_core', 'omnijet_alpha', 'vqtorch')


def prepare(names, check=False):
    verified = 0
    for name in names:
        manifest = json.loads((ROOT/'vendor'/name/'manifest.json').read_text())
        target = ROOT/('.tools' if name == 'omnijet_alpha' else 'vendor')/name
        for relative, entry in manifest['files'].items():
            destination = target/relative
            if destination.exists():
                if hashlib.sha256(destination.read_bytes()).hexdigest() != entry['sha256']:
                    raise RuntimeError(f'Modified source retained without overwriting: {destination}')
            else:
                if check:
                    raise FileNotFoundError(f'Missing pinned source: {destination}')
                with urllib.request.urlopen(entry['url'], timeout=60) as response:
                    content = response.read()
                if hashlib.sha256(content).hexdigest() != entry['sha256']:
                    raise RuntimeError(f'Upstream source hash mismatch: {entry["url"]}')
                destination.parent.mkdir(parents=True, exist_ok=True)
                with destination.open('xb') as stream:
                    stream.write(content)
            verified += 1
    print(f'Verified {verified} pinned source files; no packages installed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Verify local snapshots without downloading.')
    parser.add_argument('--source', action='append', choices=SOURCES,
                        help='Optional subset; default: all classifier snapshots.')
    args = parser.parse_args()
    prepare(args.source or SOURCES, args.check)
