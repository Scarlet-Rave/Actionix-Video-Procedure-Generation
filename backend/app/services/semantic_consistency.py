"""Read-only lexical agreement checks, never an action classifier or truth test.

Only explicit source IDs and matching motion/Qwen timestamps establish linkage.
Confidence scores, video names, procedure IDs and historical answers play no role.
"""
import json
import math
import re
from .project_paths import resolve_project_path

TAGS=('ENGAGE','MANIPULATE','WITHDRAW','REPOSITION','TRANSITION','UNDETERMINED')
PATTERNS={
    'ENGAGE':r'\b(?:engage[sd]?|engaging|contact(?:s|ed|ing)?|insert(?:s|ed|ing)?)\b',
    'MANIPULATE':r'\b(?:manipulat(?:e[sd]?|ing|ion)|turn(?:s|ed|ing)?|rotat(?:e[sd]?|ing|ion)|operat(?:e[sd]?|ing)|us(?:e[sd]?|ing))\b',
    'WITHDRAW':r'\b(?:withdraw(?:s|n|ing|al)?|remov(?:e[sd]?|ing|al)|pull(?:s|ed|ing)?\s+away|disengag(?:e[sd]?|ing))\b',
    'REPOSITION':r'\b(?:reposition(?:s|ed|ing)?|mov(?:e[sd]?|ing)\s+to\s+another\s+location)\b',
    'TRANSITION':r'\b(?:transition(?:s|ed|ing)?|moving\s+between\s+actions)\b',
}
ACTION_FIELDS=('interaction_state','hand_action','tool_motion')
NEGATION=re.compile(r'\b(?:not|no|never|without|cannot|unclear|unknown|uncertain|whether|possibly|maybe|may|might|could)\b',re.I)


def ordered(tags):return [tag for tag in TAGS if tag in tags]


def action_tags(*texts):
    """Small explicit inflections; negated/hypothetical clauses are unasserted.

    Unknown text is not guessed. Clauses containing qualifiers are skipped
    conservatively; this can miss a real action but avoids a false disagreement.
    """
    found=set()
    for text in texts:
        if not isinstance(text,str):continue
        for clause in re.split(r'[.;!?]|\b(?:but|while)\b',text,flags=re.I):
            if NEGATION.search(clause):continue
            for tag,pattern in PATTERNS.items():
                if re.search(pattern,clause,re.I):found.add(tag)
    return ordered(found) or ['UNDETERMINED']


def number(value):return type(value) in (int,float) and math.isfinite(value)


def load_evidence(source_path):
    """Read the producing workspace only; no fallback to another job or text."""
    if not source_path:return {}
    try:
        root=resolve_project_path(source_path).parent.parent
        semantic=json.loads((root/'semantic_interpretation/semantic_interpretation.json').read_text(encoding='utf-8'))
        if semantic.get('single_model') is True:
            # Same-model output is not independent upstream agreement evidence.
            return {}
        motion=json.loads((root/'motion_segmentation/motion_segments.json').read_text(encoding='utf-8'))
        segments={}
        for region in motion['regions']:
            for row in region['consolidated_segments']:
                sid=row['segment_id']
                if not isinstance(sid,str) or not sid or sid in segments:return {}
                a,b=row['start_time_seconds'],row['end_time_seconds']
                if not number(a) or not number(b) or a<0 or b<=a:return {}
                segments[sid]=dict(start_time=a,end_time=b)
        seen=set()
        for row in semantic['segments']:
            sid=row['segment_id']
            if not isinstance(sid,str) or sid in seen:return {}
            seen.add(sid)
            if sid not in segments:continue
            a,b=row['start_time_seconds'],row['end_time_seconds']
            if not number(a) or not number(b):continue
            if abs(a-segments[sid]['start_time'])>1e-6 or abs(b-segments[sid]['end_time'])>1e-6:continue
            interpretation=row['interpretation']
            if not isinstance(interpretation,dict) or interpretation.get('segment_id')!=sid:continue
            if any(not isinstance(interpretation.get(key,''),str) for key in
                   ACTION_FIELDS+('possible_action','visible_change','uncertainty')):continue
            # possible_action is a tentative hypothesis. visible_change can
            # contain a multi-action narrative. Both are shown as context, but
            # neither overrides the three explicit observable action fields.
            segments[sid]['interpretation']={key:interpretation.get(key,'') for key in
                ACTION_FIELDS+('possible_action','visible_change','uncertainty')}
        return segments
    except (OSError,ValueError,KeyError,TypeError):return {}


def assess_step(step,evidence):
    result=dict(status='INSUFFICIENT_EVIDENCE',note='Linked visual action evidence is unavailable or incomplete.',
        source_segment_ids=[],upstream_action_tags=[],procedure_action_tags=[],upstream_interpretations=[])
    refs=step.get('source_references')
    ids=refs.get('source_segments') if isinstance(refs,dict) else None
    if not isinstance(ids,list) or not ids or any(not isinstance(s,str) for s in ids) or len(set(ids))!=len(ids):return result
    result['source_segment_ids']=ids[:]
    if any(sid not in evidence or 'interpretation' not in evidence[sid] for sid in ids):return result
    a,b=step.get('start_time'),step.get('end_time')
    if not number(a) or not number(b) or b<=a:return result
    if abs(a-min(evidence[s]['start_time'] for s in ids))>1e-6 or abs(b-max(evidence[s]['end_time'] for s in ids))>1e-6:
        result['note']='Source linkage has inconsistent time ranges; review the evidence mapping.'
        return result
    upstream=[]
    for sid in ids:
        row=evidence[sid];interpretation=row['interpretation']
        tags=action_tags(*(interpretation.get(key) for key in ACTION_FIELDS))
        upstream.append(set(tags))
        result['upstream_interpretations'].append(dict(segment_id=sid,start_time=row['start_time'],
            end_time=row['end_time'],interpretation=interpretation,action_tags=tags))
    current=set(action_tags(step.get('instruction'),step.get('action')))
    total=set().union(*upstream)
    result.update(upstream_action_tags=ordered(total),procedure_action_tags=ordered(current))
    if any('UNDETERMINED' in tags for tags in upstream) or 'UNDETERMINED' in current:
        result['note']='An action meaning is undetermined; no disagreement is inferred.'
        return result
    # Linked segments can legitimately describe different phases of one step.
    # Do not vote, collapse phases or select a model's meaning as ground truth.
    if len(upstream)>1 and any(
        ('WITHDRAW' in x and 'WITHDRAW' not in y and bool(y & {'ENGAGE','MANIPULATE'})) or
        ('WITHDRAW' in y and 'WITHDRAW' not in x and bool(x & {'ENGAGE','MANIPULATE'}))
        for i,x in enumerate(upstream) for y in upstream[i+1:]):
        result['note']='Linked source segments describe mixed action phases; human interpretation is needed.'
        return result
    if {'ENGAGE','WITHDRAW'}<=total or {'ENGAGE','WITHDRAW'}<=current:
        result['note']='Action wording contains mixed engagement/withdrawal phases; no disagreement is inferred.'
        return result
    # Transition/reposition alone cannot establish manipulation or withdrawal.
    meaningful={'ENGAGE','MANIPULATE','WITHDRAW'}
    shared=total & current & meaningful
    opposed=(('WITHDRAW' in total and 'WITHDRAW' not in current and bool(current & {'ENGAGE','MANIPULATE'})) or
             ('WITHDRAW' in current and 'WITHDRAW' not in total and bool(total & {'ENGAGE','MANIPULATE'})))
    if opposed and shared:
        result['note']='Broad manipulation meaning overlaps but action phases differ; evidence is insufficient.'
    elif opposed:
        result.update(status='SEMANTIC_DISAGREEMENT',note='Final procedure wording differs from the upstream visual action interpretation. Human review is recommended.')
    elif shared or (total & current & {'REPOSITION','TRANSITION'}):
        result.update(status='CONSISTENT',note='Procedure wording shares action meaning with its linked visual evidence; this does not establish correctness.')
    else:
        result['note']='The explicit action tags do not establish compatibility or a clear opposition.'
    return result


def review_reasons(steps,tools,observations,transitions):
    reasons=[]
    if observations:reasons.append('unresolved_observations')
    if any(t.get('identity_status')=='unresolved' for t in tools):reasons.append('unresolved_tool_identity')
    if any(str(t.get('uncertainty') or '').strip() for t in tools):reasons.append('tool_uncertainty')
    if any(s.get('confidence_level')=='low' for s in steps):reasons.append('low_confidence')
    if any(str(s.get('uncertainty') or '').strip() for s in steps):reasons.append('step_uncertainty')
    if any(isinstance(t,dict) and str(t.get('uncertainty') or '').strip() for t in transitions):reasons.append('transition_uncertainty')
    if any((s.get('semantic_consistency') or {}).get('status')=='SEMANTIC_DISAGREEMENT' for s in steps):reasons.append('semantic_disagreement')
    return reasons


def annotate(steps,tools,source_path,observations=(),transitions=()):
    evidence=load_evidence(source_path)
    values=[]
    for step in steps:
        value=dict(step)
        value['semantic_consistency']=assess_step(value,evidence)
        value['review_reasons']=review_reasons([value],tools,(),())
        values.append(value)
    statuses=[s['semantic_consistency']['status'] for s in values]
    status=('REVIEW_RECOMMENDED' if 'SEMANTIC_DISAGREEMENT' in statuses else
        'CONSISTENT' if statuses and all(s=='CONSISTENT' for s in statuses) else 'INSUFFICIENT_EVIDENCE')
    summary=dict(status=status,steps_checked=len(statuses),disagreements=statuses.count('SEMANTIC_DISAGREEMENT'),
        insufficient_evidence=statuses.count('INSUFFICIENT_EVIDENCE'))
    return values,summary,review_reasons(values,tools,observations,transitions)
