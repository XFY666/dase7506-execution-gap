"""Obtain the official pinned Qwen 0.5B Q8_0 asset for low-memory inference."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = 'Qwen/Qwen2.5-0.5B-Instruct-GGUF'
REVISION = '9217f5db79a29953eb74d5343926648285ec7e67'
WEIGHTS = 'qwen2.5-0.5b-instruct-q8_0.gguf'


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'models/qwen05_gguf')
    parser.add_argument('--manifest', type=Path, default=ROOT/'followup_data/gguf_asset_manifest.json')
    args = parser.parse_args()
    api = f'https://huggingface.co/api/models/{REPOSITORY}/revision/{REVISION}?blobs=true'
    with urllib.request.urlopen(api, timeout=60) as response:
        metadata = json.load(response)
    if metadata['sha'] != REVISION:
        raise ValueError('Repository revision mismatch.')
    siblings = {row['rfilename']: row for row in metadata['siblings']}
    expected_weight_hash = siblings[WEIGHTS]['lfs']['sha256']
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    for name in [WEIGHTS, 'README.md', 'LICENSE']:
        destination = args.output/name
        expected = siblings[name].get('lfs', {}).get('sha256')
        url = f'https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{name}'
        if not destination.is_file() or (expected and sha256(destination) != expected):
            temporary = destination.with_suffix(destination.suffix+'.download')
            with urllib.request.urlopen(url, timeout=120) as response, temporary.open('wb') as handle:
                while block := response.read(2**20):
                    handle.write(block)
            if expected and sha256(temporary) != expected:
                raise ValueError(f'Publisher checksum mismatch for {name}.')
            temporary.replace(destination)
        records.append({'filename': name, 'sha256': sha256(destination),
                        'bytes': destination.stat().st_size, 'url': url,
                        'publisher_lfs_sha256': expected})
    result = {'model': REPOSITORY, 'revision': REVISION, 'quantization': 'Q8_0',
              'weights_filename': WEIGHTS, 'weights_sha256': expected_weight_hash,
              'files': records, 'acquired_utc': datetime.now(timezone.utc).isoformat()}
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    if args.manifest.exists():
        old = json.loads(args.manifest.read_text())
        if any(old.get(key) != result[key] for key in ['model', 'revision', 'quantization', 'files']):
            raise ValueError('The downloaded bytes differ from the retained manifest.')
    else:
        args.manifest.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({'verified': True, 'repository': REPOSITORY, 'revision': REVISION,
                      'weights_sha256': expected_weight_hash, 'files': len(records),
                      'bytes': sum(row['bytes'] for row in records)}), flush=True)


if __name__ == '__main__':
    main()
