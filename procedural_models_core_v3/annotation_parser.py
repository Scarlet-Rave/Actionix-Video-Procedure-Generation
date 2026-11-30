"""Official Assembly101 CSV/TXT readers. Fine and coarse IDs stay separate."""
import csv
from fractions import Fraction
from pathlib import Path
from integrity import recording_id, assert_ownership
from split_ownership import core_ownership

FINE_COUNTS = dict(verb=24, noun=90, action=1380)
COARSE_COUNTS = dict(verb=11, noun=61, action=202)


def text(value):
    return ' '.join(value.split())


def taxonomy(path, granularity):
    expected = FINE_COUNTS if granularity == 'fine' else COARSE_COUNTS if granularity == 'coarse' else None
    if expected is None:
        raise ValueError('Explicit fine/coarse namespace required')
    actions, verbs, nouns = {}, {}, {}
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            a, v, n = (int(row[k + '_id']) for k in ('action', 'verb', 'noun'))
            if a in actions:
                raise ValueError('Duplicate official action ID')
            for table, idx, label in ((verbs, v, row['verb_cls']), (nouns, n, row['noun_cls'])):
                if idx in table and table[idx] != text(label):
                    raise ValueError('Conflicting taxonomy name')
                table[idx] = text(label)
            actions[a] = dict(action_id=a, verb_id=v, noun_id=n, action=text(row['action_cls']), verb=text(row['verb_cls']), noun=text(row['noun_cls']))
    tables = dict(action=actions, verb=verbs, noun=nouns)
    for key, size in expected.items():
        if set(tables[key]) != set(range(size)):
            raise ValueError(f'{granularity} {key} taxonomy must contain exactly {size} official IDs')
    return dict(granularity=granularity, counts=expected.copy(), actions=actions, verbs=verbs, nouns=nouns)


def interval(start, end):
    a, b = int(start), int(end)
    if a < 0 or a >= b:
        raise ValueError('Invalid annotation frame interval')
    return dict(start_frame=a, end_frame=b, start_time=float(Fraction(a, 30)), end_time=float(Fraction(b, 30)),
                start_rational=[a, 30], end_rational=[b, 30], annotation_fps=30)


def fine_interval(start, end):
    """Official fine CSV bounds are inclusive, zero-based annotation frames.

    The upstream gen_fine_labels.py uses end-start+1. Retain source bounds;
    derive a positive half-open time interval through the final frame's end.
    Coarse interval() intentionally retains its existing contract.
    """
    try:
        # CSV fields are integer strings (often zero padded), not seconds/floats.
        if isinstance(start, (float, bool)) or isinstance(end, (float, bool)):
            raise ValueError('integer frame fields required')
        a, b = int(start), int(end)
    except (ValueError, TypeError) as error:
        raise ValueError(f'Invalid fine annotation frame fields: start_frame={start!r}, end_frame={end!r}; integers required') from error
    if a < 0 or b < a:
        raise ValueError(f'Invalid fine annotation frame interval: start_frame={start!r}, end_frame={end!r}; require 0 <= start_frame <= end_frame (inclusive)')
    return dict(start_frame=a, end_frame=b, raw_start_frame=str(start), raw_end_frame=str(end),
        frame_interval_semantics='inclusive', frame_count=b-a+1, end_frame_exclusive=b+1,
        start_time=float(Fraction(a, 30)), end_time=float(Fraction(b+1, 30)),
        start_rational=[a, 30], end_rational=[b+1, 30], annotation_fps=30)


def _fine_row_interval(path, line, row):
    try:
        return fine_interval(row['start_frame'], row['end_frame'])
    except (ValueError, TypeError, KeyError) as error:
        raise ValueError(f'{Path(path).name}: CSV line {line}, id={row.get("id")!r}, video={row.get("video")!r}: {error}') from error


def coarse_split_files(folder):
    rows = []
    for split in ('train', 'val', 'test'):
        for direction in ('assembly', 'disassembly'):
            path = Path(folder) / f'{split}_coarse_{direction}.txt'
            for line in path.read_text(encoding='utf-8-sig').splitlines():
                if not line.strip():
                    continue
                sid = Path(line.split()[0]).stem
                if not sid.startswith(direction + '_'):
                    raise ValueError('Coarse split direction mismatch')
                rows.append(dict(sequence_id=sid, recording_id=recording_id(sid), split=split))
    if len({r['sequence_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate official sequence ownership')
    assert_ownership(rows)
    return rows


def coarse_annotations(path, labels):
    if labels['granularity'] != 'coarse':
        raise ValueError('Fine taxonomy cannot label coarse segments')
    names = {r['action']: a for a, r in labels['actions'].items()}
    result = []
    for i, line in enumerate(Path(path).read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        values = line.split(maxsplit=2)
        if len(values) != 3 or text(values[2]) not in names:
            raise ValueError(f'Unknown/malformed coarse annotation at {path}:{i}')
        action = names[text(values[2])]
        result.append(dict(row=i, coarse_action_id=action, temporal_class_id=action + 1, **interval(*values[:2])))
    return result


def fine_annotations(path, split, labels, owners, selected_view='C10095_rgb'):
    """Caller supplies fine-master owners. Coarse split membership is irrelevant."""
    if split == 'test':
        raise ValueError('Test annotation loading disabled; preserve ownership only')
    if labels['granularity'] != 'fine':
        raise ValueError('Official fine taxonomy required')
    result, seen = [], set()
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        for line, row in enumerate(csv.DictReader(f), 2):
            video = row['video'].replace('\\', '/')
            parts = video.split('/')
            if len(parts) != 2 or Path(parts[1]).suffix.lower() != '.mp4':
                raise ValueError('Malformed official fine video identity')
            record = recording_id(parts[0])
            if owners.get(record) != split:
                raise ValueError(f'Core V3 fine recording ownership conflict: {record}; CSV split={split}, fine owner={owners.get(record)!r}')
            if Path(parts[1]).stem != selected_view:
                continue
            if row.get('is_RGB', '1') not in ('1', 'True', 'true'):
                raise ValueError('Selected view is not fixed RGB')
            a, v, n = (int(row[k + '_id']) for k in ('action', 'verb', 'noun'))
            expected = labels['actions'].get(a)
            if expected is None or (v, n) != (expected['verb_id'], expected['noun_id']):
                raise ValueError('Fine action/verb/noun mapping mismatch')
            for key in ('action', 'verb', 'noun'):
                if row.get(key + '_cls') is not None and text(row[key + '_cls']) != expected[key]:
                    raise ValueError('Fine label text disagrees with official ID')
            key = (row.get('id', str(line)), video)
            if key in seen:
                raise ValueError('Duplicate official fine annotation ID')
            seen.add(key)
            result.append(dict(annotation_id=key[0], recording_id=record, view=selected_view, split=split,
                action_id=a, verb_id=v, noun_id=n, **_fine_row_interval(path, line, row)))
    return result


def temporal_targets(times, segments):
    """203 temporal outputs: background=0, official coarse action+1. Gaps stay background."""
    result = []
    for timestamp in times:
        matches = [s for s in segments if s['start_time'] <= timestamp < s['end_time']]
        if len(matches) > 1:
            raise ValueError('Overlapping coarse labels; refuse arbitrary assignment')
        result.append(matches[0]['temporal_class_id'] if matches else 0)
    return result


def _recording_summary(values, details=False):
    values = sorted(values)
    shown = values if details else values[:5]
    return dict(count=len(values), recordings=shown, omitted=len(values)-len(shown))


def _annotation_inventory(path, labels):
    """Read-only CLI audit of all views; use fine-inclusive timing and native taxonomy."""
    records, views, count, single_frame_count = set(), {}, 0, 0
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        required = {'video', 'start_frame', 'end_frame', 'action_id', 'verb_id', 'noun_id'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError('Missing required fine annotation columns')
        for line, row in enumerate(reader, 2):
            parts = row['video'].replace('\\', '/').split('/')
            if len(parts) != 2 or Path(parts[1]).suffix.lower() != '.mp4':
                raise ValueError('Malformed official fine video identity')
            record = recording_id(parts[0]); view = Path(parts[1]).stem
            timing = _fine_row_interval(path, line, row)
            single_frame_count += timing['frame_count'] == 1
            a, v, n = (int(row[k + '_id']) for k in ('action', 'verb', 'noun'))
            expected = labels['actions'].get(a)
            if expected is None or (v, n) != (expected['verb_id'], expected['noun_id']):
                raise ValueError('Fine action/verb/noun mapping mismatch')
            for key in ('action', 'verb', 'noun'):
                if row.get(key + '_cls') is not None and text(row[key + '_cls']) != expected[key]:
                    raise ValueError('Fine label text disagrees with official ID')
            records.add(record); views.setdefault(view, set()).add(record); count += 1
    return dict(instances=count, single_frame_instances=single_frame_count, recordings=records, views=views)


def validate_fine(fine_dir, root=None, details=False):
    """Diagnostics only. No manifest updates, video payload reads or model imports."""
    from integrity import read, sha
    root = Path(root) if root is not None else Path(__file__).resolve().parent
    fine_dir = Path(fine_dir)
    view = 'C10095_rgb'
    errors, files, inventories, parsed = [], {}, {}, {}
    summary = dict(stage='validate-fine', fine_directory=str(fine_dir), selected_view=view,
        files=files, taxonomy_sizes_found=None, errors=errors,
        video_decoding=False, inference=False, training=False, files_written=False)
    labels = None
    for name in ('actions.csv', 'train.csv', 'validation.csv'):
        files[name] = dict(exists=(fine_dir / name).is_file(), parses=False)
        if not files[name]['exists']:
            errors.append('Missing ' + name)
    if files['actions.csv']['exists']:
        try:
            with (fine_dir / 'actions.csv').open(encoding='utf-8-sig', newline='') as f:
                ids = {key: set() for key in FINE_COUNTS}
                for row in csv.DictReader(f):
                    for key in ids:
                        ids[key].add(int(row[key + '_id']))
            summary['taxonomy_sizes_found'] = {key: len(values) for key, values in ids.items()}
            labels = taxonomy(fine_dir / 'actions.csv', 'fine')
            files['actions.csv']['parses'] = True
        except (OSError, ValueError, KeyError, TypeError, csv.Error) as error:
            errors.append('actions.csv: ' + str(error))
    try:
        lock = read(root / 'SPLIT_LOCK.json'); config = read(root / 'CONFIG.json')
        implementation = read(root / 'IMPLEMENTATION_LOCK.json')
        for name in ('SPLIT_LOCK.json', 'CONFIG.json'):
            if sha(root / name) != implementation['files_sha256'][name]:
                raise ValueError('Frozen Core V3 metadata hash differs: ' + name)
        if config['selected_view'] != view or lock['selected_view'] != view:
            raise ValueError('Expected selected C10095_rgb view')
    except (OSError, ValueError, KeyError, TypeError) as error:
        summary.update(validation_passed=False, core_v3_blocked=True, core_v3_blockers=[str(error)])
        errors.append(str(error))
        return summary
    # Parse the fine files before deriving ownership; never equate their cohort
    # with the separate temporal-segmentation benchmark's coarse split lists.
    for split, name in (('train', 'train.csv'), ('val', 'validation.csv')):
        if not files[name]['exists'] or labels is None:
            continue
        try:
            inventories[split] = _annotation_inventory(fine_dir / name, labels)
        except (OSError, ValueError, KeyError, TypeError, csv.Error) as error:
            errors.append(name + ': ' + str(error))
    plan = core_ownership(inventories, lock.get('coarse_benchmark_sequences', lock['official_sequences']), lock['selected_sources'])
    owners = plan['recording_ownership']
    errors.extend(plan['errors'])
    summary['split_ownership'] = plan['diagnostics']
    summary['ownership_basis'] = plan['ownership_basis']
    local = {s: set() for s in ('train', 'val', 'test')}
    content = {s: set() for s in local}
    for source in plan['selected_sources']:
        try:
            if source['view'] != view:
                continue
            split = source['split']; record = source['recording_id']
            if split not in local or owners.get(record) != split:
                raise ValueError('Local recording official ownership mismatch: ' + record)
            path = Path(source['path'])
            if not path.is_file() or path.stat().st_size != source['size_bytes']:
                raise ValueError('Local source missing/size differs: ' + record)
            local[split].add(record); content[split].add(source['source_sha256'])
        except (OSError, ValueError, KeyError, TypeError) as error:
            errors.append(str(error))
    for split, name in (('train', 'train.csv'), ('val', 'validation.csv')):
        if split not in inventories:
            continue
        try:
            parsed[split] = fine_annotations(fine_dir / name, split, labels, owners, view)
            files[name].update(parses=True, instances=inventories[split]['instances'],
                single_frame_instances=inventories[split]['single_frame_instances'], selected_view_instances=len(parsed[split]))
        except (OSError, ValueError, KeyError, TypeError, csv.Error) as error:
            errors.append(name + ': ' + str(error))
    ann_sets = {s: inventories.get(s, {}).get('recordings', set()) for s in ('train', 'val')}
    overlap = ann_sets['train'] & ann_sets['val']
    matched, unmatched_annotations, unmatched_local, counts = {}, {}, {}, {}
    for split in ('train', 'val'):
        selected = inventories.get(split, {}).get('views', {}).get(view, set())
        matches = selected & local[split]
        matched[split] = _recording_summary(matches, details)
        unmatched_annotations[split] = _recording_summary(selected - local[split], details)
        unmatched_local[split] = _recording_summary(local[split] - selected, details)
        counts[split] = dict(all_view_instances=inventories.get(split, {}).get('instances'),
            parsed_selected_view_instances=len(parsed[split]) if split in parsed else None,
            local_matched_instances=sum(r['recording_id'] in local[split] for r in parsed.get(split, [])))
    unmatched_local['unassigned'] = _recording_summary(plan['diagnostics']['local_missing_fine_ownership'], details)
    content_overlap = (content['train'] & content['val']) | (content['train'] & content['test']) | (content['val'] & content['test'])
    if overlap:
        errors.append('TRAIN/VAL annotation recording overlap')
    if content_overlap:
        errors.append('Local source SHA appears in multiple splits')
    if any(not value['parses'] for value in files.values()) and not errors:
        errors.append('Required annotation files did not parse')
    summary.update(annotation_instances=counts, local_recordings={s:len(v) for s,v in local.items()},
        matched_local_recordings=matched, unmatched_annotation_recordings=unmatched_annotations,
        unmatched_local_recordings=unmatched_local,
        train_val_recording_overlap=_recording_summary(overlap, details),
        leakage=dict(all_annotation_views_checked=True, recording_overlap_count=len(overlap),
            local_source_sha_overlap_count=len(content_overlap), local_recording_overlap_count=len(plan['diagnostics']['local_fine_split_overlap']),
            source_sha_scope='Frozen source metadata; current file existence/size checked; MP4 bytes not rehashed.'),
        validation_passed=not errors)
    blockers = list(errors)
    if any(v['count'] for v in unmatched_local.values()):
        blockers.append('Some local C10095_rgb TRAIN/VAL recordings lack selected-view fine annotations.')
    if not config.get('backbone', {}).get('local_checkpoint'):
        blockers.append('VideoMAE-S pretrained checkpoint is not configured.')
    manifest_path = root / 'LOCAL_DATA_MANIFEST.json'
    if not manifest_path.is_file() or not read(manifest_path).get('fine_instances'):
        blockers.append('Saved Core V3 data manifest has not registered fine instances; this read-only CLI does not update it.')
    summary.update(core_v3_blocked=bool(blockers), core_v3_blockers=blockers,
        readiness_scope='Annotation validation only; model/checkpoint readiness is not certified.')
    return summary


def main(argv=None):
    import argparse
    import json
    parser = argparse.ArgumentParser(description='Read-only manual validation of local Assembly101 fine annotations.')
    parser.add_argument('--stage', required=True, choices=('validate-fine',))
    parser.add_argument('--fine-dir', type=Path, default=Path(__file__).resolve().parent / 'data/fine-grained-annotations')
    parser.add_argument('--details', action='store_true', help='Print complete unmatched/overlap recording lists instead of five examples.')
    args = parser.parse_args(argv)
    try:
        summary = validate_fine(args.fine_dir, details=args.details)
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as error:
        summary = dict(stage=args.stage, validation_passed=False, core_v3_blocked=True, errors=[str(error)])
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0 if summary['validation_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
