"""Local Assembly101 inventory and explicitly accessed 16-frame datasets.

The CLI only inspects metadata; it never calls the optional decoder below.
"""
import argparse
from collections import Counter
from fractions import Fraction
import importlib.metadata
from pathlib import Path
import sys
from annotation_parser import (taxonomy, coarse_split_files, coarse_annotations,
                               fine_annotations, FINE_COUNTS)
from integrity import ROOT, PROJECT, DATA, read, sha, digest, write_new, recording_id, allowed_source, assert_ownership
from split_ownership import read_fine_membership, core_ownership, coarse_rows_for_core


def source_records(reports):
    result = {}
    for path in reports:
        report = read(path)
        if report.get('repo', report.get('repository')) != 'cvml-nus/assembly101' or report.get('revision', report.get('pinned_revision')) != 'bfc15ea5e3f0bc8f8c232af6c1b45aa137a9d967':
            raise ValueError('Local source report dataset/revision mismatch')
        for row in report['files']:
            if row.get('verification_status', row.get('download_status', '')).lower() != 'verified':
                raise ValueError('Unverified source report')
            remote = row.get('hf_path', row.get('remote_path'))
            expected = row.get('expected_sha256', row.get('repository_sha256'))
            actual = row.get('actual_sha256', row.get('sha256'))
            size = row.get('expected_bytes', row.get('repository_size_bytes'))
            local = allowed_source(row['local_path'])
            if not expected or len(expected) != 64 or expected != actual or not local.is_file() or local.stat().st_size != size:
                raise ValueError('Source attestation/size differs: ' + str(local))
            source = dict(path=str(local), source_sha256=expected, size_bytes=size, remote_path=remote,
                          verification_report=str(path), verification='previous full-SHA attestation plus current existence/size; dataset access rehashes bytes')
            if remote in result and result[remote]['source_sha256'] != expected:
                raise ValueError('Conflicting source hashes')
            result.setdefault(remote, source)
    return result


def inspect_local(config=None):
    config = config or read(ROOT / 'CONFIG.json')
    coarse = PROJECT / 'procedural_models_v32/references/coarse'
    fine = ROOT / 'local_annotations/fine-grained-annotations'
    candidates = [ROOT / 'data/fine-grained-annotations', fine, PROJECT / 'procedural_models_v32/references/annotations/fine-grained-annotations',
                  DATA / 'fine-grained-annotations']
    available = [p for p in candidates if (p / 'actions.csv').is_file()]
    if len(available) > 1 and len({sha(p / 'actions.csv') for p in available}) > 1:
        raise ValueError('Multiple conflicting fine taxonomies; choose explicitly')
    if available:
        fine = available[0]
    inputs = {str(ROOT / 'CONFIG.json'): sha(ROOT / 'CONFIG.json')}
    ownership = coarse_split_files(coarse / 'coarse_splits')
    coarse_owners = assert_ownership(ownership)
    for p in (coarse / 'coarse_splits').glob('*.txt'):
        inputs[str(p)] = sha(p)
    coarse_taxonomy = taxonomy(coarse / 'actions.csv', 'coarse')
    inputs[str(coarse / 'actions.csv')] = sha(coarse / 'actions.csv')
    all_segments = {}
    for row in ownership:
        p = coarse / 'coarse_labels' / (row['sequence_id'] + '.txt')
        if p.is_file():
            all_segments[row['sequence_id']] = coarse_annotations(p, coarse_taxonomy)
            inputs[str(p)] = sha(p)
    reports = [DATA / 'pilot_12/verification/local-source-manifest.json',
               DATA / 'broad_train32/verification/verification-report.json',
               DATA / 'broad_val12/verification/verification-report.json']
    sources = source_records(reports)
    inputs.update({str(p): sha(p) for p in reports})
    view = config['selected_view']
    selected = {}
    for remote, source in sources.items():
        if Path(remote).name != view + '.mp4':
            continue
        record = recording_id(Path(remote).parent.name)
        if Path(source['path']).parent.name != record or Path(source['path']).stem != view:
            raise ValueError('Local path and attested remote recording/view differ')
        if record in selected and selected[record]['source_sha256'] != source['source_sha256']:
            raise ValueError('Conflicting physical source for recording/view')
        selected[record] = dict(source, recording_id=record, view=view, split=coarse_owners.get(record))
    fine_paths = {s: fine / name for s, name in [('train','train.csv'),('val','validation.csv')] if (fine / name).is_file()}
    fine_membership = read_fine_membership(fine_paths)
    inputs.update({str(p): sha(p) for p in fine_paths.values()})
    plan = core_ownership(fine_membership, ownership, list(selected.values()))
    if plan['diagnostics']['fine_split_overlap'] or plan['diagnostics']['source_sha_overlap']:
        raise ValueError('Core V3 fine recording/source leakage; no automatic resolution: ' + str(plan['diagnostics']))
    local_source_count = len(selected)
    owners = plan['recording_ownership']
    selected = {s['recording_id']:s for s in plan['selected_sources']}
    assert_ownership(list(selected.values()))
    local_sequences = [dict(row, source=selected[row['recording_id']], coarse_segments=all_segments.get(row['sequence_id'], []))
                       for row in coarse_rows_for_core(ownership, owners, set(selected))]
    assert_ownership(local_sequences + list(selected.values()))
    fine_taxonomy = taxonomy(fine / 'actions.csv', 'fine') if (fine / 'actions.csv').is_file() else None
    fine_rows, fine_files = [], {}
    if fine_taxonomy:
        inputs[str(fine / 'actions.csv')] = sha(fine / 'actions.csv')
        for split, name in [('train', 'train.csv'), ('val', 'validation.csv')]:
            p = fine / name
            if not p.is_file():
                continue
            rows = fine_annotations(p, split, fine_taxonomy, owners, view)
            annotation_sha = sha(p)
            inputs[str(p)] = annotation_sha
            fine_files[split] = len(rows)
            for row in rows:
                if row['recording_id'] in selected:
                    item = dict(row, source=selected[row['recording_id']], annotation_sha256=annotation_sha)
                    item['instance_id'] = digest(item)
                    fine_rows.append(item)
    blockers = list(plan['errors'])
    if fine_taxonomy is None:
        blockers.append('Official fine actions.csv (24 verbs/90 nouns/1380 actions) is not locally available.')
    for split in ('train', 'val'):
        if split not in fine_files:
            blockers.append('Official fine ' + ('train.csv' if split == 'train' else 'validation.csv') + ' is not locally available.')
    versions = {}
    for package in ('torch', 'torchvision', 'transformers', 'numpy', 'av', 'safetensors'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = 'MISSING'
            blockers.append('Missing dependency: ' + package)
    if not config['backbone']['local_checkpoint']:
        blockers.append('No local hash-pinned VideoMAE-S pretrained encoder configured; random fallback disabled.')
    mp4s = sorted(DATA.rglob('*.mp4'))  # names/stat only, no decode or MP4 payload read
    stats = {}
    for split in ('train', 'val', 'test'):
        sequences = [r for r in local_sequences if r['split'] == split]
        segments = [s for r in sequences for s in r['coarse_segments']]
        labels = {s['coarse_action_id'] for s in segments}
        rows = [r for r in fine_rows if r['split'] == split]
        stats[split] = dict(physical_recordings=sum(s['split'] == split for s in selected.values()),
            logical_sequences=len(sequences), coarse_annotation_segments=len(segments), represented_coarse_actions=len(labels),
            fine_instances=len(rows), represented_fine_verbs=len({r['verb_id'] for r in rows}),
            represented_fine_nouns=len({r['noun_id'] for r in rows}), represented_fine_actions=len({r['action_id'] for r in rows}))
    core_sequence_metadata = [{k: row[k] for k in ('sequence_id','recording_id','split','coarse_benchmark_split')} for row in local_sequences]
    split_lock = dict(generation=config['generation'], selected_view=view, official_sequences=core_sequence_metadata,
        ownership_basis='official_fine_grained_csv', coarse_benchmark_sequences=ownership,
        coarse_benchmark_recording_ownership=coarse_owners,
        coarse_test_recordings_reserved_pending_fine_test_metadata=sorted({r['recording_id'] for r in ownership if r['split']=='test' and r['recording_id'] not in owners}),
        split_diagnostics=plan['diagnostics'],
        recording_ownership=owners, selected_sources=list(selected.values()),
        no_recording_leakage=True, no_source_hash_leakage=True, test_for_fit_or_selection=False)
    manifest = dict(generation=config['generation'], active=False, status='PREPARED_BLOCKED' if blockers else 'METADATA_READY',
        sequence_policy='official fine CSV recording ownership is master; available coarse labels inherit that Core split; coarse benchmark split is diagnostic only',
        local_video_files=len(mp4s), local_views=dict(Counter(p.stem for p in mp4s)),
        selected_view=view, selected_physical_videos=len(selected), discovered_selected_view_sources=local_source_count,
        ownership_basis='official_fine_grained_csv', split_diagnostics=plan['diagnostics'], local_statistics=stats,
        official_sequence_counts=dict(Counter(r['split'] for r in ownership)),
        official_sequence_count_basis='coarse benchmark metadata only',
        core_sequence_counts=dict(Counter(r['split'] for r in local_sequences)),
        local_fine_recordings_without_coarse_labels=sorted(set(selected)-{r['recording_id'] for r in local_sequences if r['coarse_segments']}),
        coarse_annotation_files=len(all_segments), coarse_annotation_segments=sum(map(len, all_segments.values())),
        coarse_taxonomy_counts=coarse_taxonomy['counts'],
        represented_coarse_labels={key: len({coarse_taxonomy['actions'][s['coarse_action_id']][key + '_id']
            for segments in all_segments.values() for s in segments}) for key in ('action', 'verb', 'noun')},
        fine_expected_counts=FINE_COUNTS, fine_available_taxonomy_counts=fine_taxonomy['counts'] if fine_taxonomy else dict(verb=0, noun=0, action=0),
        fine_annotation_files=fine_files, fine_annotation_root=str(fine), blockers=blockers, dependencies=versions,
        sequences=local_sequences, fine_instances=fine_rows, inputs_sha256=inputs,
        video_decoding=False, model_inference=False, training=False, downloads=False)
    return manifest, split_lock


def prepare():
    manifest, split = inspect_local()
    write_new(ROOT / 'LOCAL_DATA_MANIFEST.json', manifest)
    write_new(ROOT / 'SPLIT_LOCK.json', split)
    coarse = taxonomy(PROJECT / 'procedural_models_v32/references/coarse/actions.csv', 'coarse')
    write_new(ROOT / 'COARSE_CLASS_MAP.json', dict(coarse, background_internal_id=0, official_to_internal_offset=1))
    write_new(ROOT / 'IMPLEMENTATION_LOCK.json', dict(generation=manifest['generation'], active=False,
        files_sha256={str(p.relative_to(ROOT)): sha(p) for p in sorted(ROOT.rglob('*'))
                      if p.is_file() and p.name != 'IMPLEMENTATION_LOCK.json' and '__pycache__' not in p.parts},
        inputs_sha256=manifest['inputs_sha256']))
    return summary(manifest)


def check():
    if read(ROOT / 'CONFIG.json')['active']:
        raise ValueError('Core V3 must remain inactive')
    lock = read(ROOT / 'IMPLEMENTATION_LOCK.json')
    for name, expected in lock['files_sha256'].items():
        if sha(ROOT / name) != expected:
            raise ValueError('Core V3 artifact changed: ' + name)
    for name, expected in lock['inputs_sha256'].items():
        if sha(name) != expected:
            raise ValueError('Local annotation/source-report metadata changed: ' + name)
    preservation_path = ROOT / 'PRESERVATION_REPORT.json'
    if preservation_path.is_file():
        for name, expected in read(preservation_path)['files_sha256'].items():
            if sha(name) != expected:
                raise ValueError('Existing pipeline/experiment source changed: ' + name)
    split = read(ROOT / 'SPLIT_LOCK.json')
    assert_ownership(split['official_sequences'] + split['selected_sources'])
    for source in split['selected_sources']:
        path = allowed_source(source['path'])
        if path.stat().st_size != source['size_bytes']:
            raise ValueError('Local source size changed')
    return summary(read(ROOT / 'LOCAL_DATA_MANIFEST.json'))


def summary(manifest):
    return {k: manifest[k] for k in ('generation', 'status', 'local_video_files', 'local_views', 'selected_view',
        'local_statistics', 'coarse_annotation_files', 'coarse_annotation_segments', 'coarse_taxonomy_counts',
        'represented_coarse_labels', 'fine_available_taxonomy_counts', 'blockers', 'video_decoding', 'model_inference', 'training')}


def clip_times(sample, seconds=2., count=16):
    if sample['split'] not in ('train', 'val'):
        raise ValueError('Held-out test cannot enter recognition training/validation dataset')
    a = Fraction(*sample['start_rational']); b = Fraction(*sample['end_rational'])
    if a < 0 or a >= b:
        raise ValueError('Invalid labelled interval')
    duration = min(Fraction(str(seconds)), b - a)
    lo = (a + b - duration) / 2; hi = lo + duration
    return float(lo), float(hi), [float(lo + (i * 2 + 1) * duration / (2 * count)) for i in range(count)]


def decode_clip(path, start, end, targets):
    """Explicit future dataset access only. Bounded decode, actual PTS, repeated-frame padding."""
    import av
    import numpy as np
    frames, timestamps = [], []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        origin = stream.start_time or 0
        container.seek(int(start / float(stream.time_base)) + origin, stream=stream, backward=True)
        last, last_time = None, None
        for frame in container.decode(stream):
            if frame.pts is None:
                raise ValueError('Missing decoded PTS; no FPS-derived substitution')
            timestamp = float((frame.pts - origin) * stream.time_base)
            if timestamp < start:
                continue
            if timestamp >= end:
                break
            # Preserve source aspect ratio. The checkpoint processor resizes/crops.
            rgb = frame.to_ndarray(format='rgb24')
            last, last_time = rgb, timestamp
            while len(frames) < len(targets) and timestamp >= targets[len(frames)]:
                frames.append(rgb); timestamps.append(timestamp)
            if len(frames) == len(targets):
                break
        if last is None:
            raise ValueError('No decoded frames inside labelled clip; no out-of-interval fallback')
        observed = len(frames)
        while len(frames) < len(targets):
            frames.append(last); timestamps.append(last_time)
    return np.stack(frames), timestamps, [False] * observed + [True] * (len(targets) - observed)


class AssemblyClipDataset:
    """Fine recognition examples only; coarse segments never masquerade as fine labels."""
    def __init__(self, manifest, split, decoder=None):
        if split not in ('train', 'val'):
            raise ValueError('Test dataset access disabled in preparation branch')
        self.samples = [r for r in manifest['fine_instances'] if r['split'] == split]
        if not self.samples:
            raise FileNotFoundError('No locally matched official fine annotations for ' + split)
        self.decoder = decoder or decode_clip
        self.verified = set()
        self.config = read(ROOT / 'CONFIG.json')
        self._preprocessor = None
        self._preprocessing_contract = None

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]; source = sample['source']; path = allowed_source(source['path'])
        identity = (str(path), source['source_sha256'])
        if identity not in self.verified:
            if sha(path) != source['source_sha256']:
                raise ValueError('Source video SHA differs')
            self.verified.add(identity)
        from checkpoint_preprocessing import configured_preprocessor, preprocess_clip
        if self._preprocessor is None:
            self._preprocessor, self._preprocessing_contract = configured_preprocessor(self.config, ROOT)
        lo, hi, targets = clip_times(sample, seconds=self.config['clips']['seconds'], count=self.config['clips']['frames'])
        frames, pts, padding = self.decoder(path, lo, hi, targets)
        if len(frames) != 16 or len(pts) != 16 or any(not lo <= t < hi for t in pts):
            raise ValueError('Decoder escaped labelled clip or frame count differs')
        pixels = preprocess_clip(frames, self._preprocessor)
        return dict(pixel_values=pixels,
            labels={k: sample[k + '_id'] for k in ('verb', 'noun', 'action')},
            provenance=dict(instance_id=sample['instance_id'], recording_id=sample['recording_id'], source_sha256=source['source_sha256'],
                view=sample['view'], annotation_sha256=sample['annotation_sha256'], clip=[lo, hi], decoded_pts=pts, padding=padding,
                preprocessing_sha256=self._preprocessing_contract['identity_sha256']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Metadata-only Core V3 preparation; no inference/download/training commands.')
    parser.add_argument('--stage', choices=('prepare', 'check'), required=True)
    try:
        import json
        print(json.dumps(prepare() if parser.parse_args().stage == 'prepare' else check(), indent=2))
    except Exception as error:
        print('STOP | ' + str(error)); sys.exit(1)
