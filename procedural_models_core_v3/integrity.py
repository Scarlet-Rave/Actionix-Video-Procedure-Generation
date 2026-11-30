"""Local-only identity, recording ownership and immutable JSON utilities."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
DATA = Path.home() / 'Downloads/Dataset/Assembly101'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if read(path) != value:
            raise ValueError('Existing artifact preserved: ' + str(path))
        return
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, allow_nan=False)


def recording_id(sequence):
    for prefix in ('assembly_', 'disassembly_'):
        if sequence.startswith(prefix):
            sequence = sequence[len(prefix):]
            break
    if not sequence.startswith('nusar-') or '/' in sequence or '\\' in sequence or '..' in sequence:
        raise ValueError('Not an Assembly101 recording')
    return sequence


def allowed_source(path, data_root=DATA):
    path = Path(path).resolve()
    if not path.is_relative_to(Path(data_root).resolve()) or path.suffix.lower() != '.mp4':
        raise ValueError('Only local Assembly101 MP4 sources allowed')
    return path


def assert_ownership(rows):
    """Views and assembly/disassembly from a recording inherit one split."""
    recordings, hashes = {}, {}
    for row in rows:
        split = row['split']
        if split not in ('train', 'val', 'test'):
            raise ValueError('Unknown official split')
        record = recording_id(row.get('recording_id', row.get('sequence_id', '')))
        if row.get('sequence_id') and recording_id(row['sequence_id']) != record:
            raise ValueError('Sequence/recording identity mismatch')
        if record in recordings and recordings[record] != split:
            raise ValueError('Recording/view leakage: ' + record)
        recordings[record] = split
        value = row.get('source_sha256')
        if value:
            if value in hashes and hashes[value] != split:
                raise ValueError('Source-content leakage')
            hashes[value] = split
    return recordings
