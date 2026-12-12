"""Check exported artifact bytes without Git, models or scientific dependencies."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath


FORBIDDEN = {'.git', '.venv', 'data', 'runs'}


def artifact_path(root, relative):
    path = PurePosixPath(relative)
    if (not relative or not path.parts or '\\' in relative or ':' in relative or path.is_absolute()
            or '..' in path.parts or path.parts[0] in FORBIDDEN):
        raise ValueError(f'Invalid artifact path: {relative}')
    target = root.joinpath(*path.parts)
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Artifact escapes root: {relative}')
    return target


def verify(root):
    root = Path(root).resolve()
    manifest = json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    entries = manifest['files']
    if not entries or len({r['path'] for r in entries}) != len(entries):
        raise ValueError('Manifest must contain distinct files')
    total = 0
    for entry in entries:
        path = artifact_path(root, entry['path'])
        if path.is_symlink() or not path.is_file():
            raise ValueError(f'Missing or linked artifact: {entry["path"]}')
        data = path.read_bytes()
        if len(data) != entry['bytes'] or hashlib.sha256(data).hexdigest() != entry['sha256']:
            raise ValueError(f'Artifact bytes differ: {entry["path"]}')
        if entry.get('git_blob_sha1'):
            blob = b'blob ' + str(len(data)).encode() + b'\0' + data
            if hashlib.sha1(blob).hexdigest() != entry['git_blob_sha1']:
                raise ValueError(f'Git blob identity differs: {entry["path"]}')
        total += len(data)
    return {'all_passed': True, 'source_commit': manifest['source_commit'],
            'files_checked': len(entries), 'bytes_checked': total,
            'scope': 'Byte integrity against the manifest; not scientific or source-trust validation'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    print(json.dumps(verify(parser.parse_args().root)))
