"""Gemma 12B joint sequence reasoning; shared strict validators stay unchanged."""
from .common import PipelineError,save,read
from .gemma12_config import GENERATION
from .gemma12_client import budget
from . import gemini_generation as guards,gemini_sequence as sequence
from ..procedure_service import InputProcedure

def plans(records,config):return sequence.plan_batches(records,config,budget_estimator=budget)

def run(ctx):
    ctx.release_detector();folder=ctx.folder('semantic_interpretation')
    try:
        ctx.client.prepare_semantic()
        expected,records=sequence.prepare(ctx);batches=plans(records,ctx.client.config)
        plan=sequence.plan_record(batches);save(folder/'joint_request_plan.json',dict(generation=GENERATION,batches=plan))
        rows=[]
        for index,batch in enumerate(batches):
            value=ctx.client.generate(batch['prompt'],batch['schema'],batch['images'],folder/f'batch_{index+1:04}',
                lambda data:sequence.validate_sequence(data,batch['owned']),segment_id=f'joint-batch-{index+1}',
                image_limit=ctx.client.config.max_images_per_request,request_estimates=batch['limits'])
            rows.extend(dict(evidence=row['evidence'],output=sequence.wire_output(value)) for row,value in zip(batch['owned'],value['segments']))
        generated=guards.assemble(rows,expected);ctx.data['gemma12_draft']=generated
        result=dict(pipeline_generation=GENERATION,reasoning_mode='joint_sequence',segments=rows,request_plan=plan,
            generated_procedure=generated,semantic_consistency='Single local Gemma 3 12B joint reasoning; unchanged deterministic checks, no independent model agreement.')
        return [('gemma12_generation_json',save(folder/'semantic_interpretation.json',result))]
    finally:
        save(folder/'usage_summary.json',guards.usage_summary(folder))
        ctx.client.finish_semantic()

def finalize(ctx):
    artifact=read(ctx.folder('semantic_interpretation')/'semantic_interpretation.json')
    if artifact.get('pipeline_generation')!=GENERATION:raise PipelineError('Gemma 12B cached generation differs')
    expected,records=sequence.prepare(ctx);plan=sequence.plan_record(plans(records,ctx.client.config))
    if plan!=artifact.get('request_plan') or len(records)!=len(artifact['segments']):
        raise PipelineError('Gemma cached source/context plan changed')
    for row,record in zip(artifact['segments'],records):
        if row['evidence']!=record['evidence']:raise PipelineError('Cached Gemma evidence differs from measured evidence')
    result=guards.assemble(artifact['segments'],expected)
    if result!=artifact['generated_procedure'] or result!=ctx.data['gemma12_draft']:
        raise PipelineError('Gemma draft changed before persistence')
    InputProcedure.model_validate(result)
    ctx.data['procedure']=result;ctx.data['procedure_path']=save(ctx.folder('procedure')/'procedure.json',result)
    save(ctx.folder('procedure')/'validation_audit.json',dict(validation_success=True,pipeline_generation=GENERATION,
        bilingual_fields_preserved=True,source_accounting='exactly once',independent_llm_semantic_check=False))
    return [('procedure_json',ctx.data['procedure_path'])]
