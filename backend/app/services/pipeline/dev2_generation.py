"""Compact Qwen classifications -> deterministic bilingual procedure; strict guards."""
from pathlib import Path
from .common import PipelineError,save,read
from .dev2_config import GENERATION
from .qwen_only_client import budget,build_request
from .unit_store import store_for,digest,file_hash
from . import gemini_generation as guards,dev2_sequence as sequence
from ..procedure_service import InputProcedure

def plans(records,config):return sequence.plan_batches(records,config,budget_estimator=budget)

def diagnostics(ctx):
    from .dev2_config import GENERATION
    selections=[s.get('keyframe_selection',{}) for r in ctx.data['motion']['regions'] for s in r['consolidated_segments']]
    path=ctx.folder('development')/'diagnostics.json'
    value=read(path) if path.exists() else {'generation':GENERATION}
    fallbacks=[s for s in selections if s.get('used')]
    value.update(representative_frame_fallback_count=len(fallbacks),representative_frame_fallback_maximum_timestamp_distance=max((s['distance_seconds'] for s in fallbacks),default=0.),representative_frame_fallbacks=fallbacks)
    save(path,value)

def run(ctx):
    ctx.release_detector();folder=ctx.folder('semantic_interpretation');store=store_for(ctx)
    try:
        store.semantic_state('processing');ctx.client.prepare_semantic()
        expected,records=sequence.prepare(ctx);batches=plans(records,ctx.client.config)
        diagnostics(ctx)
        plan=sequence.plan_record(batches);save(folder/'joint_request_plan.json',dict(generation=GENERATION,batches=plan))
        for index,batch in enumerate(batches):
            spec=dict(owned_source_ids=batch['owned_source_ids'],context_source_ids=batch['context_source_ids'])
            payload,_=build_request(batch['prompt'],batch['schema'],batch['images'],ctx.client.config)
            store.register('semantic',index,spec,digest(payload))
        rows=[]
        for index,batch in enumerate(batches):
            batch_folder=store.batch_root(folder)/f'batch_{index+1:04}'
            spec=dict(owned_source_ids=batch['owned_source_ids'],context_source_ids=batch['context_source_ids'])
            payload,_=build_request(batch['prompt'],batch['schema'],batch['images'],ctx.client.config)
            store.progress(f'Qwen batch {index+1}/{len(batches)}',60+15*index/len(batches))
            def compute():
                value=ctx.client.generate(batch['prompt'],batch['schema'],batch['images'],batch_folder,
                    lambda data:sequence.validate_sequence(data,batch['owned']),segment_id=f'joint-batch-{index+1}',
                    image_limit=ctx.client.config.max_images_per_request,request_estimates=batch['limits'])
                audits=sorted((batch_folder/'attempts').glob('*/inference_metadata.json'),key=lambda p:int(p.parent.name))
                metrics=read(audits[-1]) if audits else {}
                metrics=dict(metrics,request_duration_seconds=metrics.get('duration_seconds'),raw_response_path=str(batch_folder/'attempts'/audits[-1].parent.name/'response.json') if audits else None,
                    parsed_path=str(batch_folder/'parsed.json'))
                for name in ('raw_response_path','parsed_path'):
                    path=metrics.get(name)
                    metrics[name+'_sha256']=file_hash(path) if path and Path(path).is_file() else None
                return value,metrics
            value=store.run('semantic',index,spec,digest(payload),compute,lambda v:sequence.validate_sequence(v,batch['owned']))
            store.progress(f'Qwen batch {index+1}/{len(batches)} saved',60+15*(index+1)/len(batches))
            rows.extend(dict(evidence=row['evidence'],classification=value,output=sequence.to_output(value,row['evidence'])) for row,value in zip(batch['owned'],value['segments']))
        generated=guards.assemble(rows,expected);ctx.data['qwen_only_draft']=generated
        result=dict(pipeline_generation=GENERATION,reasoning_mode='joint_sequence',segments=rows,request_plan=plan,
            generated_procedure=generated,semantic_consistency='Single local Qwen3-VL 8B joint reasoning; unchanged deterministic checks, no independent model agreement.')
        store.semantic_state('completed');store.mark_semantic_ready()
        return [('qwen_only_generation_json',save(folder/'semantic_interpretation.json',result))]
    except Exception:
        store.semantic_state('failed');raise
    finally:
        save(folder/'usage_summary.json',guards.usage_summary(store.batch_root(folder)))
        ctx.client.finish_semantic()

def finalize(ctx):
    artifact=read(ctx.folder('semantic_interpretation')/'semantic_interpretation.json')
    if artifact.get('pipeline_generation')!=GENERATION:raise PipelineError('Qwen3-VL 8B cached generation differs')
    expected,records=sequence.prepare(ctx);batches=plans(records,ctx.client.config);plan=sequence.plan_record(batches)
    # Anchor finalization to the verified accepted batch checkpoints, not only a
    # mutable consolidated JSON file. This path never performs inference.
    checkpointed=[];store=store_for(ctx)
    def missing():raise PipelineError('Accepted semantic checkpoint missing during deterministic finalization; no inference attempted')
    for index,batch in enumerate(batches):
        payload,_=build_request(batch['prompt'],batch['schema'],batch['images'],ctx.client.config)
        spec=dict(owned_source_ids=batch['owned_source_ids'],context_source_ids=batch['context_source_ids'])
        accepted=store.run('semantic',index,spec,digest(payload),missing,lambda v:sequence.validate_sequence(v,batch['owned']))
        checkpointed.extend(accepted['segments'])
    if checkpointed!=[row.get('classification') for row in artifact['segments']]:
        raise PipelineError('Consolidated classification differs from accepted semantic checkpoints')
    if plan!=artifact.get('request_plan') or len(records)!=len(artifact['segments']):
        raise PipelineError('Qwen cached source/context plan changed')
    for row,record in zip(artifact['segments'],records):
        if row['evidence']!=record['evidence']:raise PipelineError('Cached Qwen evidence differs from measured evidence')
        errors=sequence.validate_classification(row.get('classification'),record['evidence'])
        if errors or sequence.to_output(row['classification'],record['evidence'])!=row['output']:
            raise PipelineError('Cached classification or deterministic instruction differs')
    result=guards.assemble(artifact['segments'],expected)
    if result!=artifact['generated_procedure'] or result!=ctx.data['qwen_only_draft']:
        raise PipelineError('Qwen draft changed before persistence')
    InputProcedure.model_validate(result)
    ctx.data['procedure']=result;ctx.data['procedure_path']=save(ctx.folder('procedure')/'procedure.json',result)
    save(ctx.folder('procedure')/'validation_audit.json',dict(validation_success=True,pipeline_generation=GENERATION,
        bilingual_fields_preserved=True,source_accounting='exactly once',independent_llm_semantic_check=False))
    return [('procedure_json',ctx.data['procedure_path'])]
