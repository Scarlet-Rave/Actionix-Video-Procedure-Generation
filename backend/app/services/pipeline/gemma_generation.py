"""Direct multimodal segment -> bilingual procedure draft; no second LLM."""
import json
import re
from pathlib import Path
from typing import Literal
from pydantic import BaseModel,ConfigDict,Field,ValidationError
from .common import PipelineError,save,read
from .gemma_config import CANONICAL_ACTIONS,GENERATION,settings
from ..procedure_service import InputProcedure
from ..semantic_consistency import action_tags

class SegmentOutput(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True,allow_inf_nan=False)
    segment_id:str
    kind:Literal['step','supporting_transition']
    action:Literal['ENGAGE','MANIPULATE','WITHDRAW','REPOSITION','TRANSITION','UNDETERMINED']
    instruction_en:str=Field(min_length=1,max_length=600)
    instruction_ms:str=Field(min_length=1,max_length=600)
    start_time:float=Field(ge=0)
    end_time:float=Field(ge=0)
    tool:Literal['','handheld tool']
    target:str=Field(min_length=1,max_length=64)
    target_identity_status:Literal['candidate','unresolved']
    confidence_level:Literal['high','medium','low']
    evidence_summary:str=Field(min_length=1,max_length=600)
    uncertainty:str=Field(min_length=1,max_length=600)
    warnings:list[str]=Field(max_length=4)
    source_segments:list[str]

from .gemma_instruction_templates import instructions

MALAY_VERBS={'ENGAGE':('sentuh','rapatkan'),'MANIPULATE':('manipulasi','gerakkan'),
    'WITHDRAW':('tarik','jauhkan'),'REPOSITION':('ubah kedudukan','posisikan semula'),
    'TRANSITION':('beralih','peralihan'),'UNDETERMINED':('tidak dapat ditentukan','tidak jelas')}
SPECIFIC=re.compile(r'\b(tighten\w*|loosen\w*|fasten\w*|unscrew\w*|remov\w*|install\w*|adjust\w*|repair\w*|torque|clockwise|counterclockwise|wrench|screwdriver|hammer|steel|alumin\w*|plastic|ketat\w*|longgar\w*|pasang\w*|baiki|tork|sepana|keluli|pemutar\s+skru)\b',re.I)

def _segment_checks(data,evidence):
    try:value=SegmentOutput.model_validate(data)
    except ValidationError as error:return ['Invalid segment schema: '+str(error)]
    errors=[];sid=evidence['segment_id']
    if value.segment_id!=sid or value.source_segments!=[sid]:errors.append('Invalid source ownership/linkage')
    if value.start_time!=evidence['start_time'] or value.end_time!=evidence['end_time'] or value.end_time<=value.start_time:errors.append('Copy exact ordered source timestamps')
    if value.target not in evidence['target_labels']:errors.append('Unsupported target specificity')
    required_status='unresolved' if value.target=='target object' else 'candidate'
    if value.target_identity_status!=required_status:errors.append('Target uncertainty must remain explicit')
    if not value.uncertainty.strip() or value.uncertainty.strip().casefold() in ('none','certain','no uncertainty','tiada'):errors.append('Uncertainty must be preserved')
    if any(not isinstance(w,str) or not w.strip() for w in value.warnings):errors.append('Invalid warnings')
    for text in (value.instruction_en,value.instruction_ms):
        if not text.strip():errors.append('Blank bilingual instruction')
        if SPECIFIC.search(text):errors.append('Unsupported executable specificity')
        if re.search(r'\b\d+\b',text):errors.append('Unsupported numeric executable claim')
    if value.instruction_en.strip().casefold()==value.instruction_ms.strip().casefold():errors.append('Separate bilingual text required')
    tags=set(action_tags(value.instruction_en))-{'UNDETERMINED'}
    if value.action!='UNDETERMINED' and tags!={value.action}:errors.append('English instruction/canonical action mismatch')
    if value.action=='UNDETERMINED' and tags:errors.append('Undetermined output cannot assert a definite canonical action')
    if not any(verb in value.instruction_ms.casefold() for verb in MALAY_VERBS[value.action]):errors.append('Malay instruction/canonical action mismatch')
    if value.action=='UNDETERMINED' and value.kind=='step':errors.append('Undetermined action cannot be executable')
    if value.tool and 'alat tangan' not in value.instruction_ms.casefold():errors.append('Malay unresolved tool must remain generic')
    if value.kind=='step' and (not evidence['hands']['samples_with_hands'] or not evidence['spatial']['target_presence_rate_percent']):errors.append('Executable interaction lacks measured hand/target support')
    return errors

def compact_evidence(segment,source,config=None):
    config=config or settings();a,b=segment['start_frame'],segment['end_frame']
    records=[f for f in source['per_frame_results'] if a<=f['frame_number']<=b]
    def top(key):
        detections=sorted((d for f in records for d in f[key]),key=lambda d:(-d.get('confidence',0),d.get('phrase','')))
        out=[];seen=set()
        for d in detections:
            label=str(d.get('phrase') or d.get('prompt') or 'object')[:64]
            if label not in seen:
                seen.add(label);out.append(dict(label=label,score=round(d.get('confidence',0),3)))
            if len(out)>=config.max_detector_labels:break
        return out
    targets=top('target_detections');tools=top('candidate_tool_detections')
    labels=['target object']+list(dict.fromkeys(d['label'] for d in targets if d['label']!='target object'))
    parent=next((r for r in source['merged_temporal_regions'] if r['region_number']==segment['parent_hoi_region_id']),None)
    if parent is None:raise PipelineError('Segment parent evidence is missing')
    periods=[]
    for part in parent['observed_regions']:
        start=max(segment['start_time_seconds'],part['start_time']);end=min(segment['end_time_seconds'],part['end_time'])
        if end>start:periods.append(dict(start_time=start,end_time=end))
    if not periods:raise PipelineError('Segment has no observed evidence period')
    payload=dict(segment_id=segment['segment_id'],source_segments=[segment['segment_id']],observed_periods=periods,
        start_time=segment['start_time_seconds'],end_time=segment['end_time_seconds'],target_labels=labels,
        detector=dict(target_candidates=targets,tool_candidates=tools,identities='unresolved; scores are detector metadata'),
        hands=dict(analyzed_samples=len(records),samples_with_hands=sum(bool(f['hands']) for f in records),
            maximum_hands=max((len(f['hands']) for f in records),default=0)),
        spatial={k:segment['interaction_evidence'][k] for k in ('strong_interaction_percent','possible_interaction_percent','hand_detection_rate_percent','target_presence_rate_percent')},
        motion={k:segment.get(k) for k in ('mean_motion','maximum_motion','motion_standard_deviation','number_of_motion_peaks')},
        tool_identity='unresolved',target_identity='candidate or unresolved; never confirmed')
    serialized=json.dumps(payload,separators=(',',':'),allow_nan=False)
    if len(serialized.encode())>config.max_evidence_bytes:raise PipelineError('Compact HOI evidence budget exceeded; no model request sent.')
    return payload,serialized

def segment_images(segment,config=None):
    config=config or settings();paths=segment['visual_evidence']['image_paths'];times=segment['visual_evidence']['representative_timestamps_seconds']
    if not paths:raise PipelineError('No key visual evidence')
    indices=sorted(set(round(i*(len(paths)-1)/max(1,config.keyframes_per_segment-1)) for i in range(config.keyframes_per_segment)))
    return [Path(paths[i]) for i in indices],[times[i] for i in indices]


class Classification(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True,allow_inf_nan=False)
    segment_id:str
    canonical_action:Literal['ENGAGE','MANIPULATE','WITHDRAW','REPOSITION','TRANSITION','UNDETERMINED']
    start_time:float=Field(ge=0)
    end_time:float=Field(ge=0)
    source_segments:list[str]
    tool:Literal['','handheld tool']
    tool_status:Literal['unresolved','not_observed']
    target:str=Field(min_length=1,max_length=64)
    target_status:Literal['candidate','unresolved']
    confidence:Literal['high','medium','low']
    evidence_summary:str=Field(min_length=1,max_length=400)
    uncertainty:str=Field(min_length=1,max_length=300)

CLASSIFY_PROMPT="""Classify only this timestamped segment from supplied images and
machine evidence. Return classification JSON only, never instructions or SOP prose.
Allowed actions: ENGAGE, MANIPULATE, WITHDRAW, REPOSITION, TRANSITION, UNDETERMINED.
Use observed contact/motion, not mechanical purpose, intent, outcomes, tightening,
loosening or hidden identities. Unknown motion=UNDETERMINED; do not guess.
Copy any supplied canonical_action unchanged. Otherwise classify independently
from this segment; never infer sequence from segment order or historical labels.
Tools remain unresolved: 'handheld tool' only when tool candidates support it,
otherwise tool='' and tool_status='not_observed'. Do not guess exact tool types.
Choose only target_labels. Detector candidates remain candidate, not confirmed;
'target object' is unresolved. Preserve uncertainty even when action is clear.
Copy segment ID, source IDs and exact timestamps. Evidence summary is observation
only, not an executable instruction, purpose, safety advice or mechanical account.
Evidence:\n"""

def classification_schema(evidence):
    def compact(value):
        if isinstance(value,dict):return {k:compact(v) for k,v in value.items() if k!='title'}
        if isinstance(value,list):return [compact(v) for v in value]
        return value
    schema=compact(Classification.model_json_schema())
    props=schema['properties'];props['segment_id']['const']=evidence['segment_id']
    props['source_segments']['items']={'type':'string','const':evidence['segment_id']}
    props['source_segments'].update(minItems=1,maxItems=1)
    for key in ('start_time','end_time'):props[key]['const']=evidence[key]
    props['target']['enum']=evidence['target_labels']
    if evidence.get('canonical_action') in CANONICAL_ACTIONS:
        props['canonical_action']['const']=evidence['canonical_action']
    return schema

def classification_output(data):
    value=Classification.model_validate(data)
    en,ms=instructions(value.canonical_action,value.tool,value.target)
    return dict(segment_id=value.segment_id,kind='supporting_transition' if value.canonical_action in ('TRANSITION','UNDETERMINED') else 'step',
        action=value.canonical_action,instruction_en=en,instruction_ms=ms,start_time=value.start_time,end_time=value.end_time,
        tool=value.tool,target=value.target,target_identity_status=value.target_status,confidence_level=value.confidence,
        evidence_summary=value.evidence_summary,uncertainty=value.uncertainty,warnings=[],source_segments=value.source_segments)

def validate_segment(data,evidence):
    errors=_segment_checks(data,evidence)
    try:
        value=SegmentOutput.model_validate(data)
        if (value.instruction_en,value.instruction_ms)!=instructions(value.action,value.tool,value.target):
            errors.append('Instructions must exactly match controlled bilingual templates')
        action=evidence.get('canonical_action')
        if action in CANONICAL_ACTIONS and value.action!=action:errors.append('Supplied canonical action must not change')
        if value.tool and not evidence['detector']['tool_candidates']:errors.append('Tool lacks detector support')
    except (ValueError,TypeError,KeyError):
        if not errors:errors.append('Invalid deterministic instruction evidence')
    return errors

def validate_classification(data,evidence):
    try:value=Classification.model_validate(data)
    except ValidationError as error:return ['Invalid classification schema: '+str(error)]
    errors=[]
    if value.tool_status!=('unresolved' if value.tool else 'not_observed'):errors.append('Tool uncertainty must match observed support')
    errors.extend(validate_segment(classification_output(data),evidence))
    return errors

def run(ctx):
    ctx.release_detector();config=ctx.client.config;rows=[]
    folder=ctx.folder('semantic_interpretation')
    segments=sorted((s for r in ctx.data['motion']['regions'] for s in r['consolidated_segments']),key=lambda s:(s['start_time_seconds'],s['segment_id']))
    for segment in segments:
        evidence,_=compact_evidence(segment,ctx.data['hoi'],config)
        images,times=segment_images(segment,config);evidence['key_frame_timestamps']=times
        action=segment.get('canonical_action',segment.get('action'))
        if action in CANONICAL_ACTIONS:evidence['canonical_action']=action
        serialized=json.dumps(evidence,separators=(',',':'),allow_nan=False)
        if len(serialized.encode())>config.max_evidence_bytes:raise PipelineError('Compact classification evidence budget exceeded')
        data=ctx.client.generate(CLASSIFY_PROMPT+serialized,classification_schema(evidence),images,
            folder/segment['segment_id'].lower().replace('-','_'),lambda d:validate_classification(d,evidence))
        rows.append(dict(evidence=evidence,classification=data,output=classification_output(data)))
    generated=assemble(rows);ctx.data['gemma_draft']=generated
    result=dict(pipeline_generation=GENERATION,single_model=True,segments=rows,generated_procedure=generated,
        semantic_consistency='Single Gemma classification plus deterministic templates; no independent LLM agreement.')
    return [('single_model_generation_json',save(folder/'semantic_interpretation.json',result))]


def assemble(rows):
    steps=[];transitions=[];owned=[]
    for row in rows:
        item=row['output'];sid=item['segment_id'];owned.append(sid)
        errors=validate_segment(item,row['evidence'])
        if errors:raise PipelineError('Segment no longer passes validation: '+'; '.join(errors))
        periods=row['evidence']['observed_periods']
        shared=dict(action=item['action'],start_time=item['start_time'],end_time=item['end_time'],source_segments=[sid],
            evidence_periods=periods,uncertainty=item['uncertainty'],warnings=item['warnings'])
        if item['kind']=='supporting_transition':
            transitions.append(dict(shared,observation=item['instruction_en'],instruction_ms=item['instruction_ms']))
        else:
            steps.append(dict(shared,step_number=len(steps)+1,instruction=item['instruction_en'],instruction_en=item['instruction_en'],
                instruction_ms=item['instruction_ms'],tool=item['tool'],target=item['target'],target_identity_status=item['target_identity_status'],
                confidence_level=item['confidence_level'],evidence_summary=item['evidence_summary']))
    if len(owned)!=len(set(owned)):raise PipelineError('Duplicate source ownership')
    if not steps:raise PipelineError('No supported executable step; retaining observations without creating a procedure.')
    result=dict(procedure_title='Observed interaction draft',procedure_summary='Unverified bilingual draft from selected visual and machine evidence.',
        target_object=steps[0]['target'],tools=[dict(name='handheld tool',identity_status='unresolved',evidence='Machine/visual tool hypothesis only.',uncertainty='Exact tool identity unresolved.')]
            if any(s['tool'] for s in steps) else [],procedure_steps=steps,supporting_transitions=transitions,
        unresolved_observations=['Single-model draft; no independent language-model semantic agreement check.',
            'Tool and target identities remain hypotheses; bilingual wording requires human review.'])
    InputProcedure.model_validate(result)
    return result


def finalize(ctx):
    artifact=read(ctx.folder('semantic_interpretation')/'semantic_interpretation.json')
    expected=sorted((s for r in ctx.data['motion']['regions'] for s in r['consolidated_segments']),key=lambda s:(s['start_time_seconds'],s['segment_id']))
    if [r['output']['segment_id'] for r in artifact['segments']]!=[s['segment_id'] for s in expected]:
        raise PipelineError('Every actual source segment must be owned once in chronological order')
    for row,segment in zip(artifact['segments'],expected):
        measured,_=compact_evidence(segment,ctx.data['hoi'])
        _,times=segment_images(segment)
        measured['key_frame_timestamps']=times
        action=segment.get('canonical_action',segment.get('action'))
        if action in CANONICAL_ACTIONS:measured['canonical_action']=action
        if row['evidence']!=measured:raise PipelineError('Cached classification evidence differs from actual source segment')
        if validate_classification(row['classification'],row['evidence']) or classification_output(row['classification'])!=row['output']:
            raise PipelineError('Cached classification or deterministic wording changed')
    result=assemble(artifact['segments'])
    if result!=ctx.data['gemma_draft']:raise PipelineError('Cached procedure draft changed before persistence')
    InputProcedure.model_validate(result)
    ctx.data['procedure']=result;ctx.data['procedure_path']=save(ctx.folder('procedure')/'procedure.json',result)
    save(ctx.folder('procedure')/'validation_audit.json',dict(validation_success=True,pipeline_generation=GENERATION,
        bilingual_fields_preserved=True,canonical_actions=list(CANONICAL_ACTIONS),independent_llm_semantic_check=False))
    return [('procedure_json',ctx.data['procedure_path'])]
