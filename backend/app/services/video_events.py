"""Pure deterministic Phase 3C. No model, decoder, DB, GT or filesystem access."""
from copy import deepcopy
from ..schemas.video_scan import ScanResult
from ..schemas.video_events import EventTimeline

RANK_POINTS = (5,4,3,2,1)


def _action_identity(action):
    return {key:action[key] for key in ('official_id','label','verb_official_id','verb_label',
                                      'noun_official_id','noun_label')}


def _catalog(windows):
    catalog={}
    for window in windows:
        fused=window['prediction']['fused_action']
        ranked=fused['top5']
        ids=[action['official_id'] for action in ranked]
        if len(ids)!=5 or len(set(ids))!=5 or ids[0]!=fused['official_id']:
            raise ValueError('Invalid fused top-5 ownership/order at window '+str(window['window_index']))
        if _action_identity(fused)!=_action_identity(ranked[0]):
            raise ValueError('Fused top-1 metadata differs from rank 1 at window '+str(window['window_index']))
        for action in ranked:
            identity=_action_identity(action)
            if min(identity['official_id'],identity['verb_official_id'],identity['noun_official_id'])<0:
                raise ValueError('Invalid official fused label identity')
            prior=catalog.setdefault(action['official_id'],identity)
            if prior!=identity:
                raise ValueError('Inconsistent fused action identity: '+str(action['official_id']))
    return catalog


def adjacent_merge_reason(left, right):
    """Only an immediate chronological pair; never noun-only or event-vote based."""
    if right['window_index']!=left['window_index']+1:
        raise ValueError('Consolidation requires consecutive chronological window indices')
    a,b=(w['prediction']['fused_action'] for w in (left,right))
    if a['official_id']==b['official_id']:
        return 'same_fused_action'
    if a['verb_official_id']==b['verb_official_id'] and (
            a['official_id'] in {c['official_id'] for c in b['top5']} or
            b['official_id'] in {c['official_id'] for c in a['top5']}):
        return 'same_fused_verb_and_cross_top5'
    return None


def rank_vote(windows):
    """Fixed rank points; scores/probabilities never enter winner selection."""
    if not windows:
        raise ValueError('Rank vote requires member windows')
    catalog=_catalog(windows)
    votes={}
    for window in windows:
        fused=window['prediction']['fused_action']
        for rank,action in enumerate(fused['top5'],start=1):
            item=votes.setdefault(action['official_id'],dict(official_id=action['official_id'],points=0,
                top1_count=0,summed_rank=0,rank_counts=[0]*5,supporting_window_indices=[]))
            item['points']+=RANK_POINTS[rank-1]
            item['top1_count']+=int(action['official_id']==fused['official_id'])
            item['summed_rank']+=rank
            item['rank_counts'][rank-1]+=1
            item['supporting_window_indices'].append(window['window_index'])
    ranked=sorted(votes.values(),key=lambda v:(-v['points'],-v['top1_count'],v['summed_rank'],v['official_id']))
    winner=catalog[ranked[0]['official_id']]
    return (dict(official_id=winner['official_id'],label=winner['label']),
            dict(official_id=winner['verb_official_id'],label=winner['verb_label']),
            dict(official_id=winner['noun_official_id'],label=winner['noun_label']),
            dict(points_by_rank=RANK_POINTS,winner_official_id=winner['official_id'],candidates=ranked,
                 tie_breakers=('top1_count_desc','summed_rank_asc','official_id_asc')))


def consolidate_scan(raw_scan):
    """Validate an internal scan, return a separate candidate layer and raw copy."""
    scan=ScanResult.model_validate(raw_scan).model_dump(mode='json')
    windows=scan['windows']
    _catalog(windows)  # Fail on inconsistent label identity; never guess corrections.
    groups=[]
    for window in windows:
        if groups and adjacent_merge_reason(groups[-1][-1],window):
            groups[-1].append(window)
        else:
            groups.append([window])
    events=[]
    for index,members in enumerate(groups):
        action,verb,noun,support=rank_vote(members)
        events.append(dict(event_index=index,start=min(w['requested_segment']['start'] for w in members),
            end=max(w['requested_segment']['end'] for w in members),action=action,verb=verb,noun=noun,
            member_window_indices=[w['window_index'] for w in members],member_window_count=len(members),
            rank_support=support,source='deterministic_temporal_consensus'))
    result=dict(format='CORE_VIDEO_EVENT_TIMELINE_V1',video=deepcopy(scan['video']),
        scan_policy=deepcopy(scan['scan_policy']),events=events,raw_scan=deepcopy(raw_scan),
        integrity=dict(training=False,GT_used=False,thresholds_used=False,learned_smoothing=False,
            raw_predictions_preserved=True,weights_tuned=False,model_calls_in_consolidation=False,files_written=False))
    # Validate ownership/timing without replacing the preserved raw JSON.
    EventTimeline.model_validate(result)
    return result

