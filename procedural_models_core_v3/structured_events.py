"""Frozen structured predictions for future language-only procedure generation."""
import json
from pathlib import Path
import math
from integrity import sha, read, recording_id

REQUIRED_PROVENANCE = ('recording_id', 'view', 'source_sha256', 'videomae_checkpoint_sha256',
                       'temporal_checkpoint_sha256', 'heads_checkpoint_sha256', 'fine_taxonomy_sha256', 'split_lock_sha256')


def build_events(classifications, coarse_ids, edges, provenance):
    n = len(classifications)
    if len(coarse_ids) != n or len(edges) != n + 1:
        raise ValueError('One classification/coarse state per source feature cell required')
    if not all(math.isfinite(t) for t in edges) or edges[0] < 0 or any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError('Strict absolute decoded-time edge ordering required')
    if any(k not in provenance for k in REQUIRED_PROVENANCE) or provenance['view'] != 'C10095_rgb':
        raise ValueError('Complete selected-view/model/source provenance required')
    if any(not isinstance(x, int) or not 0 <= x <= 202 for x in coarse_ids):
        raise ValueError('Coarse internal ID out of range')
    events = []; i = 0
    while i < n:
        value = classifications[i]; coarse = coarse_ids[i]; j = i + 1
        while j < n and classifications[j]['action_id'] == value['action_id'] and coarse_ids[j] == coarse:
            j += 1
        # Fine changes within a coarse operation remain separate events.
        support = [f'F{k:07d}' for k in range(i, j)]
        events.append(dict(event_id=f'E{len(events)+1:05d}', start_time=float(edges[i]), end_time=float(edges[j]),
            action_id=value['action_id'], verb_id=value['verb_id'], noun_id=value['noun_id'],
            action=value['action'], verb=value['verb'], object=value['noun'],
            temporal_class_id=coarse, coarse_action_id=coarse-1 if coarse else None,
            status='recognized_action' if coarse else 'unresolved_background_overlap',
            confidence=min(c['confidence'] for c in classifications[i:j]), confidence_kind=value['confidence_kind'],
            uncertainty=['fine-head disagreement'] if any(c['head_disagreement'] for c in classifications[i:j]) else [],
            source_feature_ids=support, boundary_uncertainty='Time-cell estimates from decoded-PTS feature centers; not sub-frame timing.',
            notes='Background-overlap fine hypotheses are preserved, not executable procedure claims.' if coarse == 0 else '',
            cell_classifications=classifications[i:j]))
        i = j
    payload = dict(schema='ASSEMBLY101_CORE_V3_STRUCTURED_EVENTS_V1', generation='FYP-PIPELINE-CORE-V3-ASSEMBLY101',
        provenance=provenance, events=events, source_cell_count=n,
        qwen_contract=dict(role='language generation only', may_reclassify_actions=False, may_invent_tool=False,
            predictions_are_frozen=True, background_overlap_may_be_promoted=False))
    validate_events(payload)
    return payload


def validate_events(payload):
    if payload.get('schema') != 'ASSEMBLY101_CORE_V3_STRUCTURED_EVENTS_V1':
        raise ValueError('Unsupported structured prediction schema')
    provenance = payload.get('provenance', {})
    if any(k not in provenance for k in REQUIRED_PROVENANCE):
        raise ValueError('Incomplete structured prediction provenance')
    recording_id(provenance['recording_id'])
    if provenance['view'] != 'C10095_rgb':
        raise ValueError('Wrong selected source view')
    for key in REQUIRED_PROVENANCE:
        if key.endswith('_sha256') and (not isinstance(provenance[key], str) or len(provenance[key]) != 64 or any(c not in '0123456789abcdef' for c in provenance[key])):
            raise ValueError('Invalid structured prediction identity hash')
    owned = []; previous_end = -1.
    for index, event in enumerate(payload['events'], 1):
        if event['event_id'] != f'E{index:05d}':
            raise ValueError('Event identity/order mismatch')
        if not 0 <= event['start_time'] < event['end_time'] or event['start_time'] < previous_end:
            raise ValueError('Invalid event absolute timestamp/ordering')
        previous_end = event['end_time']
        for key, count in [('action_id', 1380), ('verb_id', 24), ('noun_id', 90)]:
            if type(event[key]) is not int or not 0 <= event[key] < count:
                raise ValueError('Fine ID outside official namespace')
        if not 0 <= event['confidence'] <= 1:
            raise ValueError('Invalid confidence')
        owned += event['source_feature_ids']
    expected = [f'F{i:07d}' for i in range(payload['source_cell_count'])]
    if owned != expected:
        raise ValueError('Missing/duplicate/out-of-order final source ownership')
    return payload


def freeze_events(path, payload):
    validate_events(payload)
    path = Path(path)
    commit = path.with_suffix(path.suffix + '.sha256')
    if path.exists() or commit.exists():
        raise ValueError('Existing prediction artifacts are immutable')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, allow_nan=False)
    with commit.open('x', encoding='ascii') as f:
        f.write(sha(path) + '\n')
    return sha(path)


def load_frozen_events(path):
    path = Path(path)
    if path.with_suffix(path.suffix + '.sha256').read_text().strip() != sha(path):
        raise ValueError('Uncommitted/changed structured prediction')
    return validate_events(read(path))
