"""Core V3 ownership: official fine CSV membership, independent of coarse benchmark.

Reads recording/view metadata only when explicitly called. Never assigns an
ambiguous recording, falls back to a coarse split, or changes input manifests.
"""
import csv
from pathlib import Path
from integrity import recording_id, assert_ownership


def read_fine_membership(paths):
    result = {}
    for split, path in paths.items():
        if split not in ('train', 'val', 'test'):
            raise ValueError('Unknown fine benchmark split')
        records, views = set(), {}
        with Path(path).open(encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f)
            if 'video' not in (reader.fieldnames or []):
                raise ValueError('Missing fine video identity column: ' + str(path))
            for line, row in enumerate(reader, 2):
                parts = row['video'].replace('\\', '/').split('/')
                if len(parts) != 2 or Path(parts[1]).suffix.lower() != '.mp4':
                    raise ValueError(f'{Path(path).name}:{line}: malformed fine video identity')
                record = recording_id(parts[0]); view = Path(parts[1]).stem
                records.add(record); views.setdefault(view, set()).add(record)
        result[split] = dict(recordings=records, views=views)
    return result


def core_ownership(fine_membership, coarse_sequences, local_sources):
    """Pure plan/diagnostics. Missing/different coarse membership is nonfatal."""
    fine, coarse = {}, {}
    for split, inventory in fine_membership.items():
        if split not in ('train', 'val', 'test'):
            raise ValueError('Unknown fine benchmark split')
        for value in inventory['recordings']:
            fine.setdefault(recording_id(value), set()).add(split)
    for row in coarse_sequences:
        record = recording_id(row.get('recording_id', row.get('sequence_id', '')))
        coarse.setdefault(record, set()).add(row['split'])
    ambiguous = [dict(recording_id=r, fine_splits=sorted(s)) for r, s in sorted(fine.items()) if len(s) != 1]
    owners = {r: next(iter(s)) for r, s in fine.items() if len(s) == 1}
    missing, different = [], []
    for record, split in sorted(owners.items()):
        if record not in coarse:
            missing.append(dict(recording_id=record, fine_split=split))
        elif coarse[record] != {split}:
            different.append(dict(recording_id=record, fine_split=split, coarse_splits=sorted(coarse[record])))
    errors = []
    if ambiguous:
        errors.append('Core V3 recording ownership conflict: a recording appears in multiple official fine splits; no automatic resolution.')
    selected, unassigned, hashes = [], set(), {}
    for source in local_sources:
        record = recording_id(source['recording_id'])
        if record not in owners:
            unassigned.add(record)
            continue
        split = owners[record]
        item = dict(source, split=split, coarse_benchmark_split=source.get('coarse_benchmark_split', source.get('split')))
        selected.append(item)
        if source.get('source_sha256'):
            hashes.setdefault(source['source_sha256'], set()).add(split)
    hash_overlap = sorted(h for h, groups in hashes.items() if len(groups) > 1)
    if hash_overlap:
        errors.append('Core V3 source-content leakage: source SHA appears in multiple fine splits.')
    if unassigned:
        errors.append('Local recordings lack unambiguous official fine ownership: ' + str(len(unassigned)))
    try:
        assert_ownership(selected)
    except ValueError as error:
        errors.append(str(error))
    local_ids = {s['recording_id'] for s in local_sources}
    local_ambiguous = [r for r in ambiguous if r['recording_id'] in local_ids]
    return dict(ownership_basis='official_fine_grained_csv', recording_ownership=owners,
        selected_sources=selected, errors=errors,
        diagnostics=dict(fine_recording_counts={s: len(v['recordings']) for s, v in fine_membership.items()},
            missing_coarse_membership=missing, different_benchmark_assignment=different,
            legacy_lookup_failure_count=len(missing)+len(different),
            fine_split_overlap=ambiguous, local_fine_split_overlap=local_ambiguous,
            local_missing_fine_ownership=sorted(unassigned), source_sha_overlap=hash_overlap,
            local_benchmark_differences=[r for r in missing+different if r['recording_id'] in local_ids],
            local_core_counts={s: len({r['recording_id'] for r in selected if r['split']==s}) for s in ('train','val','test')},
            coarse_membership_is_diagnostic_only=True))


def coarse_rows_for_core(coarse_sequences, owners, selected_recordings):
    """Use coarse labels as supervision under Core's fine-master recording split."""
    return [dict(row, split=owners[row['recording_id']], coarse_benchmark_split=row['split'])
            for row in coarse_sequences if row['recording_id'] in selected_recordings and row['recording_id'] in owners]
