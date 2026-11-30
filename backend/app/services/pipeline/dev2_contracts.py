"""DEV-2 refuses baseline replay. Source/assets/code/config bound independently."""
from dataclasses import asdict
from pathlib import Path
from .common import PROJECT,PipelineError,read
from .unit_store import digest,file_hash,atomic,UnitStore
from .dev2_config import GENERATION

def contract_material(ctx):
    folder=Path(__file__).parent
    assets=['GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py',
        'GroundingDINO/groundingdino/models/GroundingDINO/weights/groundingdino_swint_ogc.pth','models/mediapipe/hand_landmarker.task']
    # Include all perception/semantic helper bytes, not just the new modules.
    code={p.name:file_hash(p) for p in folder.glob('*.py')}
    experiments={p.name:file_hash(p) for p in (PROJECT/'experiments/Python').glob('*.py')}
    inputs={k:ctx.data.get(k) for k in ('metadata','frame_selection','target','tool_candidates','semantic_tool','localization_tool')}
    # Location is provenance, never source identity. Keep every other input exact.
    if inputs['metadata'] is not None:inputs['metadata']={k:v for k,v in inputs['metadata'].items() if k!='video'}
    return dict(generation=GENERATION,source=file_hash(ctx.video),assets={a:file_hash(PROJECT/a) for a in assets},
        code=code,experiments=experiments,config=asdict(ctx.client.config),
        inputs=inputs,
        timestamp_source='decoded_presentation_timestamp',hand_mode='IMAGE')

def contracts_for(ctx):return digest(contract_material(ctx))

def sampling_identity(ctx):
    folder=Path(__file__).parent
    return digest(dict(generation=GENERATION,target=ctx.client.config.target_prompt,
        code={n:file_hash(folder/n) for n in ('adaptive_frame_sampling.py','qwen_deepseek_pipeline.py','object_discovery.py')}))

# Exact pre-fix bytes, not an accepted arbitrary hash/override. Only atomic cache
# I/O and this proof plumbing changed; all other source/assets/config must match.
PRE_PATH_FIX_CODE={
    'dev2_cache.py':'7174d47a5b85b55970070058e08ef40f847d96a4c8438cbee0a3830356272100',
    'dev2_contracts.py':'7b412644012aaf70da37efa18acb6118bd37e3695dcd1fa39f49b6ec1e9595cc'}

PRE_SOURCE_FIX_CODE={
    'dev2_pipeline.py':'3af8e97a3814b7f6ebe11ce810feaa4a42eb19c7dbba777758e9aed4819029f1',
    'dev2_contracts.py':'4687bbe201cda2d1732ac45e3c2f9a73983304dc2ff661b7cbe74c0e214f4ba9'}

def legacy_material(ctx,material,pins):
    from copy import deepcopy
    value=deepcopy(material)
    # Reconstruct historical path-bearing JSON exactly, not a guessed source SHA.
    if 'metadata' in value['inputs']:value['inputs']['metadata']=ctx.data['metadata']
    value['code'].update({k:v for k,v in pins.items() if k in value['code']})
    return value

def verify_source(ctx):
    """Exact bytes and sampling/config/code contract; no decoder or mutation."""
    source=ctx.workspace/'discovery/source_identity.json'
    if source.exists():
        binding=read(source)
        if binding['source_sha256']!=file_hash(ctx.video):raise PipelineError('DEV-2 source SHA-256 mismatch; uploaded video bytes changed')
        if binding['sampling_sha256']!=file_hash(ctx.workspace/'discovery/frame_selection.json'):
            raise PipelineError('DEV-2 adaptive sampling integrity mismatch')
        if binding['sampling_identity']!=sampling_identity(ctx):raise PipelineError('DEV-2 adaptive sampling code/configuration changed')
    marker=ctx.workspace/'units/contract.json'
    if marker.exists():
        if read(marker)['contract']!=contracts_for(ctx):raise PipelineError('DEV-2 source/config/code checkpoint contract mismatch')
    elif not source.exists():raise PipelineError('DEV-2 saved source identity is missing; cannot prove recovery safety')

def verify_metadata(prior,actual):
    import math
    if any(prior[k]!=actual[k] for k in ('total_frames','fps','width','height')):
        raise PipelineError('DEV-2 source metadata differs from saved evidence')
    # DEV-2 persists decoded PTS duration; common.metadata derives count / FPS.
    # Compare the same convention, allowing only floating-point representation drift.
    derived=prior['total_frames']/prior['fps']
    if not math.isclose(actual['duration_seconds'],derived,rel_tol=0,abs_tol=1e-9):
        raise PipelineError('DEV-2 derived source duration differs from saved frame count/FPS')

def empty_checkpoint_recovery_plan(ctx,identity):
    """Read-only proof; never runs inference or mutates the existing job."""
    old=read(ctx.workspace/'units/contract.json')['contract']
    material=contract_material(ctx)
    if digest(material)!=identity:raise PipelineError('DEV-2 current recovery identity mismatch')
    source_fix=digest(legacy_material(ctx,material,PRE_SOURCE_FIX_CODE))==old
    original=digest(legacy_material(ctx,material,dict(PRE_SOURCE_FIX_CODE,**PRE_PATH_FIX_CODE)))==old
    if not (source_fix or original):raise PipelineError('DEV-2 cannot prove pre-path-fix source/config/assets compatibility')
    execution=read(ctx.workspace/'execution.json')
    if execution.get('status')!='failed' or [s['stage'] for s in execution.get('stages',[])]!=['object_discovery','hand_object_detection']:
        raise PipelineError('DEV-2 path-fix recovery requires failure before completed perception')
    failure=ctx.workspace/'failure.log'
    text=failure.read_text(encoding='utf-8') if failure.is_file() else ''
    path_failure=all(s in text for s in ('FileNotFoundError','dev2_cache.py','0.json.'))
    source_failure=source_fix and 'Cached evidence does not match the uploaded video.' in text and 'restore_context' in text
    if not (path_failure or source_failure):
        raise PipelineError('DEV-2 failure is not the verified first-frame atomic path defect')
    if any((ctx.workspace/'units/local').glob('*.json')) or any((ctx.workspace/'units/frame_cache').rglob('*.json')):
        raise PipelineError('DEV-2 path-fix recovery refuses to relabel existing perception checkpoints')
    from .chunk_plan import plan_chunks,ChunkConfig
    specs=plan_chunks(ctx.data['frame_selection'],ChunkConfig(ctx.client.config.chunk_owned_seconds,ctx.client.config.chunk_overlap_seconds))
    return dict(record_type='dev2_source_fix_recovery' if source_failure else 'dev2_path_fix_recovery',old_contract=old,new_contract=identity,
        proof='Exact pre-fix contract reconstructed; sampling preserved; no perception payload exists to relabel',
        failure_log_sha256=file_hash(failure),source_sha256=material['source'],
        expected_specs=specs,preserved_completed_stages=2,existing_frame_records=0)

def recover_empty_units(ctx,engine,identity):
    """Called only by explicit same-job resume, never by inspection/status."""
    from sqlalchemy import select
    from sqlalchemy.orm import Session
    from ...models import ProcessingUnit
    from .dev2_cache import atomic as safe_atomic
    proof=empty_checkpoint_recovery_plan(ctx,identity)
    archive=ctx.workspace/'units/recovery'/(proof['old_contract'][:12]+'-'+identity[:12])
    prior_proof=read(archive/'proof.json') if (archive/'proof.json').exists() else None
    with Session(engine) as session:
        rows=session.scalars(select(ProcessingUnit).where(ProcessingUnit.processing_job_id==ctx.workspace.name).with_for_update()).all()
        specs=proof['expected_specs']
        if len(rows)!=len(specs) or {r.unit_index for r in rows}!=set(range(len(specs))):
            raise PipelineError('DEV-2 empty-unit recovery ownership differs from saved chunk plan')
        for row in rows:
            spec=specs[row.unit_index]
            compatible_hash=row.configuration_hash==proof['old_contract'] or (row.configuration_hash==identity and prior_proof==proof)
            if row.kind!='local' or row.status not in ('failed','pending') or row.artifact_path or row.artifact_hash or not compatible_hash or row.specification!=spec or row.input_hash!=digest(spec):
                raise PipelineError('DEV-2 refuses incompatible or completed unit recovery')
        # Preserve original files before any compatibility metadata changes.
        for name in ('contract.json','local_domain.json','semantic_domains.json'):
            source=ctx.workspace/'units'/name;target=archive/name
            if source.exists() and not target.exists():
                target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(source.read_bytes())
        safe_atomic(archive/'proof.json',proof)
        for row in rows:row.configuration_hash=identity
        session.commit()
    safe_atomic(ctx.workspace/'units/contract.json',{'contract':identity})

def make_store(ctx,engine):
    identity=contracts_for(ctx)
    marker=ctx.workspace/'units/contract.json'
    if marker.exists() and read(marker).get('contract')!=identity:
        recover_empty_units(ctx,engine,identity)
    store=UnitStore(engine,ctx.workspace.name,ctx.workspace,identity,semantic_contract=digest(dict(generation=GENERATION,local=identity)))
    atomic(ctx.workspace/'units/local_domain.json',dict(local_hash=identity,checkpoint_contract=identity,proof={'type':'dev2-new-generation-only'}))
    return store
