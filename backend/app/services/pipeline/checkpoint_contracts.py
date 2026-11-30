"""Separate local/semantic compatibility, with a verified v3 legacy adoption path."""
from dataclasses import asdict
from pathlib import Path
from . import unit_store as u
from .common import PROJECT,PipelineError,read
V3_CODE_HASHES={'qwen_only_pipeline.py': 'e191b6d06a0f4439b85b88b5735535d705fa593882068c3668c6e46295daf4be', 'qwen_only_client.py': 'a9ea3673d624c142cb6dd3ab64dfd2c6c9fd731872463870bfc28fcb544b6ff4', 'qwen_only_config.py': 'a9bc19cd7f4cde760c5685414d68c532c63ce498b37c0108f92347077d1f3119', 'qwen_classification.py': '9727f950bb02c9db25b5770b4a1914ffb3568ce6273afbe9b8de9fac91c2d897', 'qwen_only_generation.py': '5696197f289299c39ce89f07cb1962bdc5ec99b3af0e6d51c800fc146de7c082', 'chunk_local.py': '6f16955e7fa3f9e511cfd22b6feb78314c064a69323461ea57bfb0f9e9f258bb', 'chunk_plan.py': 'a8847346d30194823a960c374f4e51b60da2a4314e7766b8634665331498406e', 'unit_store.py': 'c078edc054a3a471c15e8e7384c8d65325dfe985f7239086aec75631549086ad', 'adaptive_frame_sampling.py': 'a4dda4d5b7bec0ff02dbfd98378663a2957c44914ddc8a23934f1cb63e645e37', 'detector.py': 'cdc8c69acad466d51622de6a58f233b26744551d2b4e831a06b58e116d9ae33a', 'hoi_evidence.py': '6060173ab7e2954bc4620162e7706797f71450dd30ec05677b8b0f01af51ed4a', 'sampled_temporal.py': '7e3569eabfe74769424b9f8eb50fdc816c8d6759830d98255e01353df036a3f7', 'motion_segmentation.py': 'd66468d9feb1620cb89bd4d2069472826d83c814e2749d0286d7922b9ef2be53', 'gemini_generation.py': '707e982b7b127018567b9aff127630ca41297f8aa30c8658a816afc7c9357752', 'ministral_generation.py': '64229a28c837f0a372a8bec399275fcfafbca81693df316f2b3e99cd26acf7cc', 'gemma_instruction_templates.py': 'e1025fb71da9f6f7252679c27bf36d339cce1ca0f950c8b55c2665b0afd8eca0', 'orchestrator.py': 'e2275ae8966b3b413bb2b8b40fb05326c544cd49827f8e3808b24cb785af3ae4', 'common.py': 'b5f61d3b249d3ffb29858603bff0de99a8c60d0717991b66dac90bbe61c65f20'}
# These files change only semantic planning / checkpoint plumbing in this revision.
V3_SEMANTIC_FILES={'qwen_only_pipeline.py','qwen_only_generation.py','qwen_classification.py','unit_store.py','qwen_only_config.py','qwen_only_client.py'}

def contracts_for(ctx):
    folder=Path(__file__).parent;config=asdict(ctx.client.config)
    inputs={k:ctx.data.get(k) for k in ('metadata','frame_selection','target','tool_candidates','semantic_tool','localization_tool')}
    assets=[PROJECT/'GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py',
        PROJECT/'GroundingDINO/groundingdino/models/GroundingDINO/weights/groundingdino_swint_ogc.pth',PROJECT/'models/mediapipe/hand_landmarker.task']
    source_hash=u.file_hash(ctx.video);asset_hashes={str(p.relative_to(PROJECT)):u.file_hash(p) for p in assets}
    local_files=('chunk_local.py','chunk_plan.py','adaptive_frame_sampling.py','detector.py','hoi_evidence.py','sampled_temporal.py','motion_segmentation.py','qwen_deepseek_pipeline.py')
    local_hash=u.digest(dict(domain='qwen-local-v1',source=source_hash,assets=asset_hashes,inputs=inputs,
        config={k:config[k] for k in ('target_prompt','tool_prompts','chunk_owned_seconds','chunk_overlap_seconds')},
        code={n:u.file_hash(folder/n) for n in local_files}))
    manifest=ctx.workspace/'units/local_domain.json';old_contract=ctx.workspace/'units/contract.json'
    if manifest.exists():
        prior=read(manifest)
        if prior['local_hash']!=local_hash:raise PipelineError('Local source/configuration hash changed; completed perception cannot be reused')
        checkpoint_contract=prior['checkpoint_contract']
        if not old_contract.exists() or read(old_contract).get('contract')!=checkpoint_contract:raise PipelineError('Local compatibility proof differs from checkpoint contract')
        proof=prior.get('proof')
    elif old_contract.exists():
        # Reproduce the original complete v3 contract using pinned bytes ONLY
        # for changed semantic/plumbing files, actual bytes for local code/assets.
        code={str((folder/n).relative_to(PROJECT)):(h if n in V3_SEMANTIC_FILES else u.file_hash(folder/n)) for n,h in V3_CODE_HASHES.items()}
        code.update(asset_hashes)
        legacy_config=dict(config,model='qwen3-vl:8b')
        legacy=u.digest(dict(generation='qwen3-vl-8b-chunked-development-v3',config=legacy_config,source_sha256=source_hash,code_and_assets=code,pipeline_inputs=inputs))
        checkpoint_contract=read(old_contract)['contract']
        if checkpoint_contract!=legacy:raise PipelineError('Cannot prove legacy local checkpoint compatibility; original v3 source/configuration hash differs')
        proof=dict(type='verified-original-v3-contract',original_contract=legacy,pinned_semantic_code={n:V3_CODE_HASHES[n] for n in sorted(V3_SEMANTIC_FILES)})
    else:checkpoint_contract=local_hash;proof=dict(type='new-local-domain')
    semantic_files=('qwen_classification.py','qwen_only_client.py','qwen_only_generation.py','gemini_generation.py','ministral_generation.py','gemma_instruction_templates.py','unit_store.py','checkpoint_contracts.py')
    from .qwen_only_config import GENERATION,MODEL_DIGEST
    semantic_hash=u.digest(dict(domain='qwen-semantic-v1',generation=GENERATION,model_digest=MODEL_DIGEST,local_hash=local_hash,config={k:v for k,v in config.items() if k not in ('chunk_owned_seconds','chunk_overlap_seconds')},code={n:u.file_hash(folder/n) for n in semantic_files}))
    return dict(local_hash=local_hash,checkpoint_contract=checkpoint_contract,semantic_hash=semantic_hash,proof=proof)

def make_store(ctx,engine):
    from ...migrate_chunks import migrate
    from sqlalchemy.exc import SQLAlchemyError
    try:migrate(engine)
    except SQLAlchemyError:raise PipelineError('Chunk persistence schema unavailable; run python -m app.migrate_chunks --admin locally.') from None
    values=contracts_for(ctx)
    store=u.UnitStore(engine,ctx.workspace.name,ctx.workspace,values['checkpoint_contract'],semantic_contract=values['semantic_hash'])
    # Never rewrite completed local rows/files or their original hashes.
    u.atomic(ctx.workspace/'units/local_domain.json',{k:v for k,v in values.items() if k!='semantic_hash'})
    return store

def saved_context(video,workspace,config):
    from types import SimpleNamespace
    from .common import Context
    from .object_discovery import select_target
    hand=read(workspace/'hand_object_detection/object_hand_detection.json')
    data=dict(metadata=read(workspace/'discovery/video_metadata.json'),frame_selection=read(workspace/'discovery/frame_selection.json'),
        target=select_target(read(workspace/'discovery/object_discovery.json')),tool_candidates=hand['tool_detection_prompts'],
        semantic_tool=hand['semantic_tool_candidate'],localization_tool=hand['localization_tool_candidate'])
    return Context(video,workspace,SimpleNamespace(config=config),data=data)
