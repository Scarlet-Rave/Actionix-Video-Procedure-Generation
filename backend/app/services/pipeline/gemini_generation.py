"""Compact measured evidence + cached keyframes -> bilingual Gemini draft."""
import hashlib,json
from pathlib import Path
from .common import PipelineError,save,read
from .gemini_config import GENERATION
from . import ministral_generation as safeguards
from ..procedure_service import InputProcedure

PROMPT='''Interpret only the supplied segment images and measured machine evidence.
Return the required concise structured JSON: canonical action in action, English
and Malay instructions expressing exactly that action, exact times/source IDs,
tool, target, confidence and explicit uncertainty. Canonical vocabulary:
ENGAGE, MANIPULATE, WITHDRAW, REPOSITION, TRANSITION, UNDETERMINED.
Copy any supplied canonical_action unchanged. Otherwise use visible motion only;
unclear actions are UNDETERMINED supporting_transition, never executable steps.
Prefer supported generic wording. No invented purpose, intent, outcome, hidden
components, mechanical explanation, safety advice or extra executable specificity.
Do not infer tightening, loosening, fastening, adjustment, removal, cutting,
pressure or rotation merely from plausible context. Existing deterministic
specificity safeguards still apply. Detector labels/scores are hypotheses, not
confirmed identities or action reliability. Use only supplied target_labels;
generic target stays generic. Tool must be empty when unobserved, otherwise only
handheld tool, unresolved (Malay alat tangan), never a guessed subtype.
English uses the canonical verb. Malay action verbs: ENGAGE=Sentuh;
MANIPULATE=Manipulasi; WITHDRAW=Tarik ... menjauhi; REPOSITION=Ubah kedudukan;
TRANSITION=Beralih; UNDETERMINED=tidak jelas. One visible action per instruction;
no invented additional verbs. TRANSITION/UNDETERMINED use supporting_transition.
warnings=[] unless chosen verbatim from supported_warnings. Keep uncertainty.
Example only, not evidence: Manipulate the target object using the handheld tool.
/ Manipulasi objek sasaran menggunakan alat tangan.
Evidence:
'''

def compact_evidence(segment,source,config):
    evidence,_=safeguards.compact_evidence(segment,source,config)
    periods=sorted(evidence['observed_periods'],key=lambda p:(p['start_time'],p['end_time']))
    merged=[]
    for period in periods:
        if merged and period['start_time']<=merged[-1]['end_time']:
            merged[-1]['end_time']=max(merged[-1]['end_time'],period['end_time'])
        else:merged.append(dict(period))
    evidence['observed_periods']=merged
    action=segment.get('canonical_action',segment.get('action'))
    if action in safeguards.CANONICAL_ACTIONS:evidence['canonical_action']=action
    evidence['supported_warnings']=['Tool identity unresolved.','Target identity is a candidate or unresolved.']
    if len(merged)>1:evidence['supported_warnings'].append('Observation gaps exist within this segment.')
    return evidence

def keyframes(segment,config):
    visual=segment['visual_evidence'];paths=visual['image_paths'];times=visual['representative_timestamps_seconds']
    if len(paths)!=len(times):raise PipelineError('Keyframe paths/timestamps differ.')
    candidates=sorted(((Path(p),t) for p,t in zip(paths,times)
        if segment['start_time_seconds']<=t<=segment['end_time_seconds']),key=lambda pair:pair[1])
    unique=[];seen=set()
    for path,timestamp in candidates:
        h=hashlib.sha256(path.read_bytes()).hexdigest()
        if h not in seen:unique.append((path,timestamp));seen.add(h)
    if not unique:raise PipelineError('No existing representative keyframe for segment; no video decoding fallback.')
    chosen=[unique[0]]
    if len(unique)>1 and config.keyframes_per_segment==2:chosen.append(unique[-1])
    return [p for p,_ in chosen],[t for _,t in chosen]

def evidence_for(segment,source,config,workspace):
    evidence=compact_evidence(segment,source,config);images,times=keyframes(segment,config)
    if any(not p.resolve().is_relative_to(Path(workspace).resolve()) for p in images):
        raise PipelineError('Keyframe evidence must be inside this job workspace.')
    evidence['key_frame_timestamps']=times
    serialized=json.dumps(evidence,separators=(',',':'),allow_nan=False)
    if len(serialized.encode())>config.max_evidence_bytes:raise PipelineError('Compact Gemini evidence exceeds configured byte budget; request not sent.')
    return evidence,images,serialized

def output_schema(evidence):
    schema=safeguards.SegmentOutput.model_json_schema()
    def clean(value):
        if isinstance(value,dict):return {k:clean(v) for k,v in value.items() if k!='title'}
        if isinstance(value,list):return [clean(v) for v in value]
        return value
    schema=clean(schema);props=schema['properties']
    for name in ('segment_id','start_time','end_time'):props[name]['const']=evidence[name]
    props['source_segments'].update(minItems=1,maxItems=1,items={'type':'string','const':evidence['segment_id']})
    props['target']['enum']=evidence['target_labels']
    if evidence.get('canonical_action'):props['action']['const']=evidence['canonical_action']
    return schema

def validate_output(data,evidence):
    # Reuse all existing direct bilingual schema/action/specificity/uncertainty checks.
    errors=safeguards.validate_segment(data,evidence)
    try:value=safeguards.SegmentOutput.model_validate(data)
    except ValueError:return errors
    if evidence.get('canonical_action') and value.action!=evidence['canonical_action']:
        errors.append('Supplied canonical action must not change')
    if value.tool and not evidence['detector']['tool_candidates']:errors.append('Tool lacks detector support')
    expected_kind='supporting_transition' if value.action in ('TRANSITION','UNDETERMINED') else 'step'
    if value.kind!=expected_kind:errors.append('Canonical action/kind mismatch')
    if any(w not in evidence['supported_warnings'] for w in value.warnings):errors.append('Unsupported warning')
    if value.kind=='step' and value.target.casefold() not in value.instruction_en.casefold():
        errors.append('English instruction must preserve the selected target')
    return errors

def assemble(rows,expected):
    if [r['output']['segment_id'] for r in rows]!=[s['segment_id'] for s in expected]:
        raise PipelineError('Every source segment must occur once in chronological order')
    for row in rows:
        errors=validate_output(row['output'],row['evidence'])
        if errors:raise PipelineError('Hybrid source validation failed: '+'; '.join(errors))
    return safeguards.assemble(rows)

def usage_summary(folder):
    attempts=[read(p) for p in folder.glob('*/attempts/*/inference_metadata.json')]
    totals={key:sum(a[key] for a in attempts if a.get(key) is not None) for key in
        ('prompt_tokens','candidate_tokens','total_tokens','thoughts_tokens')}
    return dict(api_requests=sum(a.get('api_attempt_count',int(a['api_request_sent'])) for a in attempts),
        requests_with_usage=sum(a.get('total_tokens') is not None for a in attempts),
        requests_with_unknown_usage=sum(a.get('api_attempt_count',int(a['api_request_sent']))-int(a.get('total_tokens') is not None) for a in attempts),
        token_totals_reported=totals,total_request_seconds=sum(a['duration_seconds'] for a in attempts),
        attempts=attempts)

def ordered(ctx):return sorted((s for r in ctx.data['motion']['regions'] for s in r['consolidated_segments']),key=lambda s:(s['start_time_seconds'],s['segment_id']))

def run(ctx):
    from .gemini_sequence import run as joint_run
    return joint_run(ctx)

def finalize(ctx):
    from .gemini_sequence import finalize as joint_finalize
    return joint_finalize(ctx)
