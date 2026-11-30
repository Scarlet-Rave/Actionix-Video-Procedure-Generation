"""Default local Qwen3-VL 8B development runner with isolated generation history."""
import re
from pathlib import Path
from sqlalchemy.orm import Session
from ...models import ProcessingJob
from .common import PipelineError,read,save
from .orchestrator import Runner
from .qwen_only_config import GENERATION,PREVIOUS_GENERATION
from .qwen_only_client import QwenOnly
from .qwen_deepseek_pipeline import prepare
from . import chunk_local,qwen_only_generation

def active_stages():return dict(object_discovery=prepare,hand_object_detection=chunk_local.detector_setup,hoi_evidence=chunk_local.run,
    motion_segmentation=chunk_local.temporal,visual_interpretation=qwen_only_generation.run,
    procedure_reasoning=qwen_only_generation.finalize,document_generation=chunk_local.documents)

class QwenOnlyRunner(Runner):
    pipeline_generation=GENERATION
    def __init__(self,engine=None,output=None,stages=None,client_factory=QwenOnly):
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
            if prior_generation not in (GENERATION,PREVIOUS_GENERATION):
                raise PipelineError('Historical job requires its preserved generation; cannot resume under Qwen3-VL 8B.')
            if prior_generation==PREVIOUS_GENERATION and (len(previous.get('stages',[]))<2 or not (folder/'units/contract.json').exists()):
                raise PipelineError('Historical Thinking job lacks independently verifiable local checkpoints; refusing migration.')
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
                    from .qwen_only_config import settings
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
        super().restore_context(ctx,1 if count==2 else count,actual)
        if count:ctx.data['frame_selection']=read(ctx.workspace/'discovery/frame_selection.json')
        if count>=2:
            hand=read(ctx.workspace/'hand_object_detection/object_hand_detection.json')
            ctx.data.update(tool_candidates=hand['tool_detection_prompts'],semantic_tool=hand['semantic_tool_candidate'],localization_tool=hand['localization_tool_candidate'])
        if count>=2:
            from .unit_store import store_for
            store_for(ctx)  # Verify source/config before any resumed stage executes.
        if count>=5:ctx.data['qwen_only_draft']=read(ctx.workspace/'semantic_interpretation/semantic_interpretation.json')['generated_procedure']


def production_store(ctx,engine):
    from .checkpoint_contracts import make_store
    return make_store(ctx,engine)
