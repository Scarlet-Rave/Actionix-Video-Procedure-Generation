"""Optional, deterministic presentation metadata. Never changes recognition or wording."""
from copy import deepcopy
import os

FLAG = 'ACTIONIX_DRAFT_ORGANIZATION'
POLICY = 'exact_target_adjacent_v1'
PRIMARY = {'remove', 'screw', 'unscrew', 'position', 'position screw on', 'remove screw from'}
HANDLING = {'pick up', 'put down', 'rotate', 'pass', 'inspect', 'tilt up', 'tilt down'}
ROLES = {
    'primary_operation': 'Primary operation',
    'supporting_observation': 'Supporting observation — not a standalone instruction',
    'standalone_observation': 'Standalone handling observation — relationship not established',
    'unclassified_event': 'Unclassified event — procedural importance requires review',
}
REASONS = {
    'single_window': 'Only one recognition window supports this event; verify it against the video.',
    'raw_fused_disagreement': 'Raw action and fused action predictions disagree in linked windows.',
    'varying_window_winners': 'Linked windows do not all prefer this event label.',
    'overlapping_opposites': 'Opposing operation labels occur in overlapping windows on this target; verify their order.',
    'unsupported_fields': 'Tool or target cannot be matched exactly to the recorded action label.',
    'unclassified_role': 'The procedural importance of this action has not been established.',
}
UNAVAILABLE = {
    'calibrated_confidence': 'Calibrated confidence is unavailable.',
    'raw_action_comparison': 'Raw/fused comparison metadata is unavailable for some linked windows.',
    'rank_support': 'Window-rank corroboration metadata is unavailable.',
}


def enabled():
    value = os.environ.get(FLAG, '0')
    if value not in ('0', '1'):
        raise ValueError(FLAG + ' must be 0 or 1')
    return value == '1'


def norm(value):
    return ' '.join(value.casefold().split())


def verb(event):
    value = norm(event['verb']['label'])
    return value.removeprefix('attempt to ')


def role(event):
    return 'primary_operation' if verb(event) in PRIMARY else (
        'standalone_observation' if verb(event) in HANDLING else 'unclassified_event')


def exact_fields(event, step):
    label = norm(event['verb']['label']) + ' ' + norm(step['target'])
    if step['tool'] is not None: label += ' with ' + norm(step['tool'])
    return label == norm(event['action']['label'])


def compatible(a, b, steps):
    left, right = steps[a['event_index']], steps[b['event_index']]
    return (exact_fields(a, left) and exact_fields(b, right)
            and a['noun']['official_id'] == b['noun']['official_id']
            and norm(left['target']) == norm(right['target'])
            and (norm(left['tool']) if left['tool'] is not None else None)
                == (norm(right['tool']) if right['tool'] is not None else None))


def structure(events, steps):
    """One operation per group. Ambiguous handling between two anchors stays separate."""
    by_id = {s['event_index']: s for s in steps}
    anchors = {e['event_index']: e['event_index'] if role(e) == 'primary_operation' else None for e in events}
    def touches(a, b):
        return min(a['end'], b['end']) >= max(a['start'], b['start'])
    index = 0
    while index < len(events):
        if role(events[index]) != 'standalone_observation':
            index += 1; continue
        end = index
        while (end + 1 < len(events) and role(events[end + 1]) == 'standalone_observation'
               and compatible(events[end], events[end + 1], by_id) and touches(events[end], events[end + 1])):
            end += 1
        candidates = []
        for neighbor, edge in ((index - 1, index), (end + 1, end)):
            if (0 <= neighbor < len(events) and role(events[neighbor]) == 'primary_operation'
                    and compatible(events[edge], events[neighbor], by_id) and touches(events[edge], events[neighbor])):
                candidates.append(events[neighbor]['event_index'])
        if len(candidates) == 1:
            for event in events[index:end + 1]: anchors[event['event_index']] = candidates[0]
        index = end + 1
    supports = {}
    for event in events:
        anchor = anchors[event['event_index']]
        if anchor is not None and role(event) == 'standalone_observation':
            supports.setdefault(anchor, []).append(event['event_index'])
    groups = {}; result = {}
    for event in events:
        eid = event['event_index']; anchor = anchors[eid]
        key = ('operation', anchor) if anchor is not None else ('standalone', eid)
        groups.setdefault(key, len(groups) + 1)
        result[eid] = dict(policy=POLICY, role=(
            'supporting_observation' if role(event) == 'standalone_observation' and anchor is not None else role(event)),
            group_number=groups[key], primary_event_index=anchor,
            supporting_event_indices=supports.get(anchor, []))
    return result


def organize(draft, raw_scan=None):
    """Return a separate copy. Original steps, evidence, facts and sentences stay intact."""
    result = deepcopy(draft); events = result['source_events']; steps = result['steps']
    layout = structure(events, steps)
    windows = {w['window_index']: w for w in (raw_scan or {}).get('windows', [])}
    opposites = {'screw': 'unscrew', 'unscrew': 'screw', 'position': 'remove', 'remove': 'position',
                 'position screw on': 'remove screw from', 'remove screw from': 'position screw on'}
    step_by_id = {s['event_index']: s for s in steps}
    for index, (event, step) in enumerate(zip(events, steps)):
        meta = layout[event['event_index']]; codes = []; missing = ['calibrated_confidence']; disagreements = []
        if event['member_window_count'] == 1: codes.append('single_window')
        for wid in event['member_window_indices']:
            prediction = windows.get(wid, {}).get('prediction', {})
            raw, fused = prediction.get('raw_action', {}), prediction.get('fused_action', {})
            if type(raw.get('official_id')) is not int or type(fused.get('official_id')) is not int:
                if 'raw_action_comparison' not in missing: missing.append('raw_action_comparison')
            elif raw['official_id'] != fused['official_id']: disagreements.append(wid)
        if disagreements: codes.append('raw_fused_disagreement')
        winner = next((c for c in event.get('rank_support', {}).get('candidates', [])
                       if c['official_id'] == event['action']['official_id']), None)
        if winner is None or type(winner.get('top1_count')) is not int: missing.append('rank_support')
        elif winner['top1_count'] < event['member_window_count']: codes.append('varying_window_winners')
        for neighbor in events[max(0, index - 1):index] + events[index + 1:index + 2]:
            if (opposites.get(verb(event)) == verb(neighbor)
                    and compatible(event, neighbor, step_by_id)
                    and min(event['end'], neighbor['end']) > max(event['start'], neighbor['start'])):
                codes.append('overlapping_opposites'); break
        if not exact_fields(event, step): codes.append('unsupported_fields')
        if meta['role'] == 'unclassified_event': codes.append('unclassified_role')
        step['organization'] = dict(meta, review_reasons=[dict(code=c, message=REASONS[c]) for c in codes],
            metadata_unavailable=missing, raw_fused_disagreement_window_indices=disagreements)
    return result


def details(meta):
    """Reader-facing projection shared by previews, saved records and documents."""
    if not meta: return []
    lines = [ROLES[meta['role']]]
    if meta['role'] == 'supporting_observation':
        lines.append('Supports source event ' + str(meta['primary_event_index']) + ' (original identifiers retained).')
    if meta['review_reasons']:
        lines.append('Needs verification: ' + ' '.join(r['message'] for r in meta['review_reasons']))
    lines.extend(UNAVAILABLE[key] for key in meta['metadata_unavailable'])
    return lines
