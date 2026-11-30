"""Minimal joint Qwen classifications; deterministic bilingual and source expansion."""
import copy,hashlib,json
from typing import Literal
from pydantic import BaseModel,ConfigDict,Field,ValidationError
from .common import PipelineError
from .gemini_client import image_bytes
from .gemma_instruction_templates import instructions
from . import gemini_generation as guards

SEQUENCE_PROMPT='''Classify the owned segments using chronological images and measured evidence.
Output only {"segments":[...]} with seven fields per result: segment_id,
canonical_action, tool, tool_status, target, target_status, confidence.
No English/Malay instructions, timestamps, warnings, summaries, reasoning or prose.
Compare previous/current/next context: first contact/attachment supports ENGAGE;
sustained interaction supports MANIPULATE; separation supports WITHDRAW; movement
to another location supports REPOSITION. TRANSITION for supported transition;
uncertain action=UNDETERMINED. Do not force a sequence or invent unsupported intent.
Copy any upstream canonical_action. Emit each owned_source_id exactly once, in
order; never emit context_only sources. Pool references are shared measured data.
Use only supplied target_labels; target object is unresolved, other labels remain
candidate, never confirmed. Required target/status pairs:
{"target":"target object","target_status":"unresolved"}; a supplied detector label
such as assembly uses target_status="candidate". The generic target object must
NEVER use candidate. Confidence does not confirm an identity.
Required tool/status pairs: {"tool":"handheld tool","tool_status":"unresolved"}
only with tool support, or {"tool":"","tool_status":"not_observed"} when no tool
is established. NEVER pair empty tool with unresolved, or handheld tool with
not_observed. Detector candidates alone do not require asserting a visible tool.
No guessed identities, purposes or outcomes.
Images are indexed in attached order; timestamps belong to input evidence only.
Evidence:
'''

class Classification(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True,allow_inf_nan=False)
    segment_id:str=Field(min_length=1,max_length=128)
    canonical_action:Literal['ENGAGE','MANIPULATE','WITHDRAW','REPOSITION','TRANSITION','UNDETERMINED']
    tool:Literal['','handheld tool']
    tool_status:Literal['unresolved','not_observed']
    target:str=Field(min_length=1,max_length=64)
    target_status:Literal['candidate','unresolved']
    confidence:Literal['high','medium','low']

def schema_for(owned):
    def clean(value):
        if isinstance(value,dict):return {k:clean(v) for k,v in value.items() if k!='title'}
        if isinstance(value,list):return [clean(v) for v in value]
        return value
    item=clean(Classification.model_json_schema())
    item['properties']['segment_id']['enum']=[r['evidence']['segment_id'] for r in owned]
    item['properties']['target']['enum']=list(dict.fromkeys(t for r in owned for t in r['evidence']['target_labels']))
    # Native structured generation must express the same target/status and tool/status relations
    # as the unchanged semantic validator, rather than independent enums.
    variants=[]
    for status,labels in (('unresolved',[t for t in item['properties']['target']['enum'] if t=='target object']),
                          ('candidate',[t for t in item['properties']['target']['enum'] if t!='target object'])):
        if not labels:continue
        for tool,tool_status in (('','not_observed'),('handheld tool','unresolved')):
            variant=copy.deepcopy(item)
            variant['properties']['target']['enum']=labels
            variant['properties']['target_status']['enum']=[status]
            variant['properties']['tool']['enum']=[tool]
            variant['properties']['tool_status']['enum']=[tool_status]
            variants.append(variant)
    return dict(type='object',additionalProperties=False,required=['segments'],properties={
        'segments':dict(type='array',minItems=len(owned),maxItems=len(owned),items={'anyOf':variants})})

def to_output(data,evidence):
    value=Classification.model_validate(data)
    en,ms=instructions(value.canonical_action,value.tool,value.target)
    warnings=[];uncertainty=[]
    if value.tool_status=='unresolved':
        warnings.append('Tool identity unresolved.');uncertainty.append('Exact tool identity unresolved.')
    else:uncertainty.append('No tool identity established.')
    warnings.append('Target identity is a candidate or unresolved.')
    uncertainty.append('Target identity unresolved.' if value.target_status=='unresolved' else 'Target identity is a detector candidate, not confirmed.')
    if len(evidence['observed_periods'])>1:warnings.append('Observation gaps exist within this segment.')
    if value.canonical_action=='UNDETERMINED':uncertainty.append('Action is undetermined.')
    if value.confidence=='low':uncertainty.append('Classification confidence is low.')
    return dict(segment_id=value.segment_id,kind='supporting_transition' if value.canonical_action in ('TRANSITION','UNDETERMINED') else 'step',
        action=value.canonical_action,instruction_en=en,instruction_ms=ms,
        start_time=evidence['start_time'],end_time=evidence['end_time'],source_segments=[evidence['segment_id']],
        tool=value.tool,target=value.target,target_identity_status=value.target_status,confidence_level=value.confidence,
        uncertainty=' '.join(uncertainty),warnings=warnings,
        evidence_summary='Classified from segment images and measured evidence; identities remain hypotheses.')

def validate_classification(data,evidence):
    try:value=Classification.model_validate(data)
    except ValidationError as error:return ['Invalid minimal classification schema: '+str(error)]
    errors=[]
    if value.segment_id!=evidence['segment_id']:errors.append('Invalid source ownership')
    if value.tool_status!=('unresolved' if value.tool else 'not_observed'):errors.append('Tool uncertainty must match tool presence')
    # All previous semantic and output safeguards also validate deterministic expansion.
    errors.extend(guards.validate_output(to_output(data,evidence),evidence))
    return errors

def validate_sequence(value,owned):
    if not isinstance(value,dict) or set(value)!={'segments'} or not isinstance(value['segments'],list):
        return ['Invalid minimal sequence schema']
    expected=[r['evidence']['segment_id'] for r in owned];rows=value['segments']
    if [r.get('segment_id') if isinstance(r,dict) else None for r in rows]!=expected:
        return ['Every owned source must occur exactly once in chronological order; context-only outputs forbidden']
    return [row['evidence']['segment_id']+': '+error for data,row in zip(rows,owned) for error in validate_classification(data,row['evidence'])]

def prepare(ctx):
    from . import gemini_generation as g
    segments=g.ordered(ctx)
    if not segments:raise PipelineError('No temporal segments for joint reasoning')
    ids=[s['segment_id'] for s in segments]
    if len(ids)!=len(set(ids)):raise PipelineError('Duplicate temporal source IDs')
    records=[]
    for i,segment in enumerate(segments):
        # Build before enforcing the final request budget: the legacy early
        # per-segment byte cap can reject repeated periods before union/dedup.
        # This construction-only proxy never changes runtime/model settings;
        # build_batch still enforces the real text/image/context budget.
        from types import SimpleNamespace
        evidence_config=SimpleNamespace(**dict(vars(ctx.client.config),max_evidence_bytes=float('inf')))
        evidence,paths,_=g.evidence_for(segment,ctx.data['hoi'],evidence_config,ctx.workspace)
        # Rank existing keyframes using measured hand/tool/target support only.
        # No new detector call or image interpretation is introduced.
        times=evidence['key_frame_timestamps'];samples=ctx.data['hoi']['per_frame_results'];scores=[]
        for timestamp in times:
            nearest=min(samples,key=lambda f:(abs(f['timestamp_seconds']-timestamp),f['frame_number']))
            score=(8*bool(nearest.get('hands'))+4*bool(nearest.get('candidate_tool_detections'))+
                2*bool(nearest.get('target_detections'))+int(nearest.get('evidence_state')=='strong_interaction_evidence'))
            scores.append(score)
        records.append(dict(evidence=evidence,images=paths,times=evidence['key_frame_timestamps'],frame_scores=scores,
            previous_source_id=ids[i-1] if i else None,next_source_id=ids[i+1] if i+1<len(ids) else None))
    return segments,records

def _model_evidence(value):
    # Explicit non-semantic fields only; no substring truncation or dropping
    # measurements, timestamps, candidate labels/scores or uncertainty.
    debug={'debug','debug_metadata','diagnostics','trace','raw_metadata'}
    if isinstance(value,dict):return {k:_model_evidence(v) for k,v in value.items() if k not in debug}
    if isinstance(value,list):return [_model_evidence(v) for v in value]
    return value

def build_batch(records,start,end,config,budget_estimator=None):
    owned=records[start:end];owners=list(range(start,end))
    neighbors=[i for i in (start-1,end) if 0<=i<len(records)]
    context=list(neighbors);chosen={i:list(range(min(len(records[i]['images']),config.keyframes_per_segment))) for i in owners}
    chosen.update({i:[0] for i in neighbors})
    if any(not indices for indices in chosen.values()):raise PipelineError('Owned/context segment lacks a representative frame')
    encoded={(i,j):hashlib.sha256(image_bytes(path,config)).hexdigest() for i in owners+neighbors for j,path in enumerate(records[i]['images'])}
    changes=[];attempts=[];compact=False
    def pack():
        images=[];hash_indices={};entries=[];pool={};pool_ids={};indices=sorted(owners+context)
        for i in indices:
            record=records[i];e=copy.deepcopy(record['evidence'])
            if compact:e=_model_evidence(e)
            measured={k:e.pop(k) for k in ('detector','hands','spatial','motion','tool_identity','target_identity','supported_warnings')}
            if compact:
                measured['detector'].pop('identities',None)  # Redundant with explicit identity/uncertainty fields.
                e.pop('source_segments',None)  # Duplicates segment_id and owned_source_ids.
            key=json.dumps(measured,sort_keys=True,separators=(',',':'),allow_nan=False)
            if key not in pool_ids:
                name='e'+str(len(pool_ids));pool_ids[key]=name;pool[name]=measured
            e.pop('key_frame_timestamps',None);refs=[]
            for j in sorted(chosen[i],key=lambda j:record['times'][j]):
                h=encoded[i,j]
                if h not in hash_indices:hash_indices[h]=len(images);images.append(record['images'][j])
                refs.append(dict(image_index=hash_indices[h],timestamp=record['times'][j],role='representative' if len(chosen[i])==1 or j==0 else 'end_boundary'))
            entries.append(dict(e,measured_evidence_ref=pool_ids[key],context_only=i not in owners,
                previous_source_id=record['previous_source_id'],next_source_id=record['next_source_id'],keyframes=refs))
        payload=dict(owned_source_ids=[r['evidence']['segment_id'] for r in owned],segments=entries,evidence_pool=pool)
        schema=schema_for(owned);prompt=SEQUENCE_PROMPT+json.dumps(payload,separators=(',',':'),allow_nan=False)
        text_bytes=len(prompt.encode())+len(json.dumps(schema,separators=(',',':')).encode())
        limits=dict(image_count=len(images),text_and_schema_utf8_bytes=text_bytes,estimated_input_tokens=text_bytes+2048*len(images)+512,
            estimated_total_tokens=text_bytes+2048*len(images)+512+config.max_output_tokens,estimate_is_not_exact=True)
        if budget_estimator is not None:limits=budget_estimator(prompt,schema,images,config)
        fits=(len(images)<=config.max_images_per_request and limits['text_and_schema_utf8_bytes']<=config.max_request_bytes and limits['estimated_total_tokens']<=config.max_estimated_request_tokens)
        attempt=dict(context_source_ids=[records[i]['evidence']['segment_id'] for i in context],limits=limits,fits=fits)
        attempts.append(attempt)
        return dict(owned=owned,owned_source_ids=payload['owned_source_ids'],context_source_ids=attempt['context_source_ids'],
            omitted_context_source_ids=[records[i]['evidence']['segment_id'] for i in neighbors if i not in context],
            payload=payload,images=images,prompt=prompt,schema=schema,limits=limits,fits=fits,
            degradation=list(changes),preflight_attempts=list(attempts))
    batch=pack()
    # Farthest source-time gap is least useful; ties drop next before previous.
    def distance(i):
        gap=(owned[0]['evidence']['start_time']-records[i]['evidence']['end_time'] if i<start else records[i]['evidence']['start_time']-owned[-1]['evidence']['end_time'])
        return (max(0,gap),i>=end)
    for i in sorted(neighbors,key=distance,reverse=True):
        if batch['fits']:break
        context.remove(i);changes.append(dict(action='omit_optional_context',source_id=records[i]['evidence']['segment_id']))
        batch=pack()
    if not batch['fits']:
        compact=True;changes.append(dict(action='remove_explicit_debug_and_redundant_metadata'));batch=pack()
    if not batch['fits']:
        for i in owners:
            if len(chosen[i])<=1:continue
            record=records[i];scores=record.get('frame_scores',[0]*len(record['images']))
            best=max(chosen[i],key=lambda j:(scores[j],-record['times'][j],-j))
            chosen[i]=[best];changes.append(dict(action='reduce_owned_keyframes_to_one',source_id=record['evidence']['segment_id'],timestamp=record['times'][best]))
            batch=pack()
            if batch['fits']:break
    return batch

def plan_batches(records,config,budget_estimator=None):
    batches=[];start=0
    while start<len(records):
        end=start+1;batch=build_batch(records,start,end,config,budget_estimator)
        if not batch['fits']:
            limits=batch['limits']
            raise PipelineError('Owned semantic segment cannot fit Qwen safe context budget: '+','.join(batch['owned_source_ids'])+
                '; estimated_input='+str(limits['estimated_input_tokens'])+'; reserved_output='+str(config.max_output_tokens)+
                '; estimated_total='+str(limits['estimated_total_tokens'])+'; num_ctx='+str(config.max_estimated_request_tokens)+
                '; images='+str(len(batch['images']))+'; text_bytes='+str(limits['text_and_schema_utf8_bytes'])+'; optional_context=0')
        while end<len(records):
            candidate=build_batch(records,start,end+1,config,budget_estimator)
            if not candidate['fits']:break
            end+=1;batch=candidate
        batches.append(batch);start=end
    if [sid for b in batches for sid in b['owned_source_ids']]!=[r['evidence']['segment_id'] for r in records]:raise PipelineError('Joint batch source ownership mismatch')
    return batches

def plan_record(batches):
    return [dict(batch_index=i+1,owned_source_ids=b['owned_source_ids'],context_source_ids=b['context_source_ids'],
        omitted_context_source_ids=b['omitted_context_source_ids'],degradation=b['degradation'],preflight_attempts=b['preflight_attempts'],
        limits=b['limits'],input=b['payload']) for i,b in enumerate(batches)]
