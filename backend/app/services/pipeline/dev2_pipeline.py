"""Default local Qwen3-VL 8B development runner with isolated generation history."""
import re
from pathlib import Path
from sqlalchemy.orm import Session
from ...models import ProcessingJob
from .common import PipelineError,read,save
from .orchestrator import Runner
from .dev2_config import GENERATION,Dev2Config
from .qwen_only_client import QwenOnly
from .qwen_deepseek_pipeline import prepare as base_prepare
from . import dev2_local as chunk_local,dev2_generation as qwen_only_generation

class Dev2Client(QwenOnly):
    def __init__(self,**kwargs):
        kwargs.setdefault('config',Dev2Config());super().__init__(**kwargs)

def prepare(ctx):
    outputs=base_prepare(ctx)
    ctx.data['metadata']['duration_seconds']=ctx.data['frame_selection']['duration_seconds']
    save(ctx.folder('discovery')/'video_metadata.json',ctx.data['metadata'])
    from .dev2_contracts import sampling_identity
    from .unit_store import file_hash
    source=save(ctx.folder('discovery')/'source_identity.json',dict(source_sha256=file_hash(ctx.video),
        sampling_sha256=file_hash(ctx.folder('discovery')/'frame_selection.json'),sampling_identity=sampling_identity(ctx)))
    outputs.append(('source_identity_json',source))
    return outputs

def active_stages():return dict(object_discovery=prepare,hand_object_detection=chunk_local.detector_setup,hoi_evidence=chunk_local.run,
    motion_segmentation=chunk_local.temporal,visual_interpretation=qwen_only_generation.run,
    procedure_reasoning=qwen_only_generation.finalize,document_generation=chunk_local.documents)

class Dev2Runner(Runner):
    pipeline_generation=GENERATION
    def __init__(self,engine=None,output=None,stages=None,client_factory=Dev2Client):
        super().__init__(engine,output,stages or active_stages(),client_factory)
        def durable_client():
            client=client_factory()
            client.unit_store_factory=lambda ctx:production_store(ctx,self.engine)
            return client
        self.client_factory=durable_client
    def execute(self,job_id):
        folder=self.output/job_id;marker=folder/'pipeline_generation.json'
        if (folder/'execution.json').exists():
            previous=read(folder/'execution.json')
            if previous.get('status')!='failed':
                raise PipelineError('Historical completed/active job is immutable; cannot resume under Qwen3-VL 8B.')
            prior_generation=read(marker).get('generation') if marker.exists() else None
            if prior_generation!=GENERATION:
                raise PipelineError('Historical job requires its preserved generation; cannot resume under Qwen3-VL 8B.')
        with Session(self.engine) as session:
            job=session.get(ProcessingJob,job_id)
            if re.match(r'^EvaluationVideo\d+',job.video.original_filename,re.I):
                raise PipelineError('Formal evaluation video cannot run in Qwen3-VL 8B DEVELOPMENT mode.')
        try:
            # Replanning happens only when the user explicitly starts/resumes this
            # same job. No detector, decoder, worker or model is invoked here.
            if (folder/'execution.json').exists() and (folder/'units/contract.json').exists():
                previous=read(folder/'execution.json')
                if previous.get('status')=='failed' and len(previous.get('stages',[]))>=2:
                    from .checkpoint_contracts import saved_context
                    from .dev2_config import Dev2Config
                    settings=Dev2Config
                    from ..project_paths import resolve_project_path
                    with Session(self.engine) as session:video=resolve_project_path(session.get(ProcessingJob,job_id).video.file_path)
                    store=production_store(saved_context(video,folder,settings()),self.engine)
                    if store.semantic_replanned and len(previous['stages'])>4:
                        from .unit_store import atomic
                        previous=dict(previous,stages=previous['stages'][:4],semantic_replan='Local stages preserved; incompatible semantic revision archived')
                        atomic(folder/'execution.json',previous)
                        with Session(self.engine) as session:
                            record=session.get(ProcessingJob,job_id);record.progress_percent=60;session.commit()
        except Exception as error:
            from ...models.common import utcnow
            from .unit_store import atomic
            from uuid import uuid4
            message=str(error) if isinstance(error,PipelineError) else 'Checkpoint recovery failed before inference; preserved work was not rerun.'
            atomic(folder/'semantic_revisions/recovery_errors'/f'{uuid4().hex}.json',dict(error_type=type(error).__name__,error=message,at=utcnow().isoformat()))
            with Session(self.engine) as session:
                record=session.get(ProcessingJob,job_id);record.status=record.video.status='failed';record.completed_at=utcnow();record.error_message=message;session.commit()
            return
        save(marker,dict(generation=GENERATION));return super().execute(job_id)
    def restore_context(self,ctx,count,actual):
        # Baseline restoration compares absolute paths and decoded PTS duration
        # against count/FPS exactly. DEV-2 verifies content and like-for-like metadata.
        if count:
            from .object_discovery import select_target
            from .dev2_contracts import verify_source,verify_metadata
            root=ctx.workspace
            prior=read(root/'discovery/video_metadata.json')
            verify_metadata(prior,actual)
            discovery=read(root/'discovery/object_discovery.json')
            ctx.data.update(metadata=prior,discovery=discovery,target=select_target(discovery),
                frame_selection=read(root/'discovery/frame_selection.json'))
        if count>=2:
            hand=read(ctx.workspace/'hand_object_detection/object_hand_detection.json')
            ctx.data.update(tool_candidates=hand['tool_detection_prompts'],semantic_tool=hand['semantic_tool_candidate'],localization_tool=hand['localization_tool_candidate'])
        if count>=2:
            from .unit_store import store_for
            store_for(ctx)  # Verify source/config before any resumed stage executes.
        if count:verify_source(ctx)
        if count>=3:ctx.data['hoi']=read(root/'hoi_evidence/full_video_generic_hoi_evidence.json')
        if count>=4:ctx.data['motion']=read(root/'motion_segmentation/motion_segments.json')
        if count>=5:
            ctx.data['semantic']=read(root/'semantic_interpretation/semantic_interpretation.json')
            ctx.data['qwen_only_draft']=ctx.data['semantic']['generated_procedure']
        if count>=6:
            from sqlalchemy import select
            from ...models import Procedure
            from ..project_paths import resolve_project_path
            ctx.data['procedure_path']=root/'procedure/procedure.json'
            ctx.data['procedure']=read(ctx.data['procedure_path'])
            with Session(self.engine) as session:
                matches=session.scalars(select(Procedure).where(Procedure.video_id==session.get(ProcessingJob,ctx.workspace.name).video_id)).all()
                ctx.data['procedure_id']=next((p.id for p in matches if p.source_json_path and resolve_project_path(p.source_json_path).resolve()==ctx.data['procedure_path'].resolve()),None)
            if not ctx.data['procedure_id']:raise PipelineError('Validated procedure persistence is missing.')


def production_store(ctx,engine):
    from .dev2_contracts import make_store
    return make_store(ctx,engine)
