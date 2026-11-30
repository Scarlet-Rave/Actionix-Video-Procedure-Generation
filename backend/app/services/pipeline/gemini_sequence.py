"""Joint chronological development reasoning with bounded adjacent-context batches."""
import copy,hashlib,json
from .common import PipelineError,save,read
from .gemini_client import image_bytes
from .gemini_config import GENERATION

SEQUENCE_PROMPT='''Reason jointly over the chronological temporal sequence below.
Compare previous/current/following segments, changes in hand/tool/target contact,
approach, first contact/attachment, persistent manipulation, and separation.
Persistent contact/manipulation supports MANIPULATE; first contact/attachment
supports ENGAGE; withdrawal/separation near a segment's end must be considered
when choosing WITHDRAW. Do not assume this example ordering actually occurred,
invent an action, or force ENGAGE/MANIPULATE/WITHDRAW when evidence is unclear.
Return one JSON object with segments: an ordered array for owned_source_ids ONLY.
Each owned segment appears exactly once. context_only segments are read-only
previous/next context, never additional outputs or merged/duplicated ownership.
Use canonical_action and evidence_reason in the response. Preserve every original
source ID and exact timestamps. Compare neighbors before selecting each action.
Shared evidence_pool references are measured evidence, not missing information.
Image indices are zero based in attached-image order; shared images may link to
multiple timestamps without being uploaded twice. Final/end boundary images are
especially relevant to separation; preserve uncertainty about unobserved gaps.
The following conservative per-result requirements apply to EVERY output, while
reasoning uses the complete supplied sequence, not independent segment calls:
'''

def wire_output(value):
    from . import gemini_generation as g
    expected=(set(g.safeguards.SegmentOutput.model_fields)-{'action','evidence_summary'})|{'canonical_action','evidence_reason'}
    if not isinstance(value,dict) or set(value)!=expected:
        raise ValueError('Joint segment fields must exactly match the structured schema')
    result=dict(value)
    result['action']=result.pop('canonical_action')
    result['evidence_summary']=result.pop('evidence_reason')
    return result

def schema_for(owned):
    from . import gemini_generation as g
    item=g.output_schema(owned[0]['evidence']);props=item['properties']
    for name in ('segment_id','start_time','end_time'):props[name].pop('const',None)
    props['segment_id']['enum']=[r['evidence']['segment_id'] for r in owned]
    props['source_segments']['items']={'type':'string','enum':props['segment_id']['enum']}
    props['target']['enum']=list(dict.fromkeys(t for r in owned for t in r['evidence']['target_labels']))
    props['canonical_action']=props.pop('action');props['canonical_action'].pop('const',None)
    props['evidence_reason']=props.pop('evidence_summary')
    item['required']=[{'action':'canonical_action','evidence_summary':'evidence_reason'}.get(k,k) for k in item['required']]
    return dict(type='object',additionalProperties=False,required=['segments'],properties={
        'segments':dict(type='array',minItems=len(owned),maxItems=len(owned),items=item)})

def validate_sequence(value,owned):
    from . import gemini_generation as g
    if not isinstance(value,dict) or set(value)!={'segments'} or not isinstance(value['segments'],list):
        return ['Invalid joint sequence schema']
    outputs=value['segments'];expected=[r['evidence']['segment_id'] for r in owned]
    if [v.get('segment_id') if isinstance(v,dict) else None for v in outputs]!=expected:
        return ['Every owned source must occur exactly once in chronological order; context-only outputs forbidden']
    errors=[]
    for output,row in zip(outputs,owned):
        try:normalized=wire_output(output)
        except (KeyError,TypeError,ValueError):
            errors.append('Joint segment fields must exactly match the structured schema');continue
        errors.extend(g.validate_output(normalized,row['evidence']))
    return errors

def prepare(ctx):
    from . import gemini_generation as g
    segments=g.ordered(ctx)
    if not segments:raise PipelineError('No temporal segments for joint reasoning')
    ids=[s['segment_id'] for s in segments]
    if len(ids)!=len(set(ids)):raise PipelineError('Duplicate temporal source IDs')
    records=[]
    for i,segment in enumerate(segments):
        evidence,paths,_=g.evidence_for(segment,ctx.data['hoi'],ctx.client.config,ctx.workspace)
        records.append(dict(evidence=evidence,images=paths,times=evidence['key_frame_timestamps'],
            previous_source_id=ids[i-1] if i else None,next_source_id=ids[i+1] if i+1<len(ids) else None))
    return segments,records

def build_batch(records,start,end,config,budget_estimator=None):
    from . import gemini_generation as g
    owned=records[start:end];indices=list(range(max(0,start-1),min(len(records),end+1)))
    chosen={i:[0] for i in indices}
    encoded={}
    for i in indices:
        for j,path in enumerate(records[i]['images']):
            encoded[i,j]=hashlib.sha256(image_bytes(path,config)).hexdigest()
    def pack():
        images=[];hash_indices={};entries=[];pool={};pool_ids={}
        for i in indices:
            record=records[i];e=copy.deepcopy(record['evidence'])
            measured={k:e.pop(k) for k in ('detector','hands','spatial','motion','tool_identity','target_identity','supported_warnings')}
            key=json.dumps(measured,sort_keys=True,separators=(',',':'))
            if key not in pool_ids:
                name='e'+str(len(pool_ids));pool_ids[key]=name;pool[name]=measured
            e.pop('key_frame_timestamps',None)
            refs=[]
            for j in chosen[i]:
                h=encoded[i,j]
                if h not in hash_indices:
                    hash_indices[h]=len(images);images.append(record['images'][j])
                refs.append(dict(image_index=hash_indices[h],timestamp=record['times'][j],
                    role='representative' if j==0 else 'end_boundary'))
            entries.append(dict(e,measured_evidence_ref=pool_ids[key],context_only=not start<=i<end,
                previous_source_id=record['previous_source_id'],next_source_id=record['next_source_id'],keyframes=refs))
        payload=dict(owned_source_ids=[r['evidence']['segment_id'] for r in owned],segments=entries,evidence_pool=pool)
        schema=schema_for(owned)
        prompt=SEQUENCE_PROMPT+g.PROMPT.replace('canonical action in action','canonical action in canonical_action')+json.dumps(payload,separators=(',',':'),allow_nan=False)
        text_bytes=len(prompt.encode())+len(json.dumps(schema,separators=(',',':')).encode())
        # Deliberately conservative planning estimate, not an exact tokenizer count.
        estimated_input=text_bytes+2048*len(images)+512
        limits=dict(image_count=len(images),text_and_schema_utf8_bytes=text_bytes,
            estimated_input_tokens=estimated_input,estimated_total_tokens=estimated_input+config.max_output_tokens,
            estimate_method='UTF-8 byte upper-bound text estimate + 2048/image + 512 envelope; not exact')
        if budget_estimator is not None:
            limits=budget_estimator(prompt,schema,images,config)
            text_bytes=limits['text_and_schema_utf8_bytes']
        fits=(len(images)<=config.max_images_per_request and text_bytes<=config.max_request_bytes and
            limits['estimated_total_tokens']<=config.max_estimated_request_tokens)
        return dict(owned=owned,owned_source_ids=payload['owned_source_ids'],
            context_source_ids=[records[i]['evidence']['segment_id'] for i in indices if not start<=i<end],
            payload=payload,images=images,prompt=prompt,schema=schema,limits=limits,fits=fits)
    batch=pack()
    if not batch['fits']:return batch
    # One image per segment first. Add end/transition boundaries only if all budgets fit.
    priorities=sorted(indices,key=lambda i:(i!=len(records)-1,i not in (start,end-1),i))
    for i in priorities:
        if config.keyframes_per_segment<2 or len(records[i]['images'])<2:continue
        chosen[i].append(1);candidate=pack()
        if candidate['fits']:batch=candidate
        else:chosen[i].pop()
    return batch

def plan_batches(records,config,budget_estimator=None):
    batches=[];start=0
    while start<len(records):
        end=min(len(records),start+config.max_segments_per_request)
        while end>start:
            batch=build_batch(records,start,end,config,budget_estimator)
            if batch['fits']:break
            end-=1
        if end==start:
            raise PipelineError('Joint request cannot fit the safe budget with adjacent context; independent fallback forbidden.')
        batches.append(batch);start=end
    if [sid for b in batches for sid in b['owned_source_ids']]!=[r['evidence']['segment_id'] for r in records]:
        raise PipelineError('Joint batch source ownership mismatch')
    return batches

def plan_record(batches):
    return [dict(batch_index=i+1,owned_source_ids=b['owned_source_ids'],context_source_ids=b['context_source_ids'],
        limits=b['limits'],input=b['payload']) for i,b in enumerate(batches)]

def run(ctx):
    from . import gemini_generation as g
    ctx.release_detector();ctx.client.release();folder=ctx.folder('semantic_interpretation')
    try:
        expected,records=prepare(ctx);batches=plan_batches(records,ctx.client.config)
        plan=plan_record(batches);save(folder/'joint_request_plan.json',dict(generation=GENERATION,batches=plan))
        rows=[]
        for i,batch in enumerate(batches):
            result=ctx.client.generate(batch['prompt'],batch['schema'],batch['images'],folder/f'batch_{i+1:04}',
                lambda value:validate_sequence(value,batch['owned']),segment_id=f'joint-batch-{i+1}',
                image_limit=ctx.client.config.max_images_per_request,request_estimates=batch['limits'])
            rows.extend(dict(evidence=row['evidence'],output=wire_output(output)) for row,output in zip(batch['owned'],result['segments']))
        generated=g.assemble(rows,expected);ctx.data['gemini_draft']=generated
        artifact=dict(pipeline_generation=GENERATION,reasoning_mode='joint_sequence',segments=rows,
            request_plan=plan,generated_procedure=generated,
            semantic_consistency='Joint chronological Gemini reasoning with read-only boundary context and unchanged deterministic validators.')
        return [('hybrid_generation_json',save(folder/'semantic_interpretation.json',artifact))]
    finally:save(folder/'usage_summary.json',g.usage_summary(folder))

def finalize(ctx):
    from . import gemini_generation as g
    from ..procedure_service import InputProcedure
    artifact=read(ctx.folder('semantic_interpretation')/'semantic_interpretation.json')
    if artifact.get('pipeline_generation')!=GENERATION:raise PipelineError('Hybrid cache generation differs')
    expected,records=prepare(ctx);plan=plan_record(plan_batches(records,ctx.client.config))
    if artifact.get('request_plan')!=plan:raise PipelineError('Joint cached context/image budget plan differs from actual evidence')
    if len(artifact['segments'])!=len(records):raise PipelineError('Joint source count differs')
    for row,record in zip(artifact['segments'],records):
        if row['evidence']!=record['evidence']:raise PipelineError('Cached hybrid evidence differs from measured source')
    result=g.assemble(artifact['segments'],expected)
    if result!=artifact['generated_procedure'] or result!=ctx.data['gemini_draft']:
        raise PipelineError('Hybrid draft differs before persistence')
    InputProcedure.model_validate(result)
    ctx.data['procedure']=result;ctx.data['procedure_path']=save(ctx.folder('procedure')/'procedure.json',result)
    save(ctx.folder('procedure')/'validation_audit.json',dict(validation_success=True,pipeline_generation=GENERATION,
        bilingual_fields_preserved=True,independent_llm_semantic_check=False,source_accounting='exactly once'))
    return [('procedure_json',ctx.data['procedure_path'])]
