"""Selectable development-only hybrid; historical generations cannot be mixed."""
import re
from sqlalchemy.orm import Session
from ...models import ProcessingJob
from ..project_paths import resolve_project_path
from .orchestrator import Runner
from .common import PipelineError,read,save
from .gemini_config import GENERATION
from .gemini_client import Gemini
from . import gemini_generation,hoi_evidence,motion_segmentation,document_generation
from .qwen_deepseek_pipeline import prepare,detector_setup

def active_stages():
    return dict(object_discovery=prepare,hand_object_detection=detector_setup,hoi_evidence=hoi_evidence.run,
        motion_segmentation=motion_segmentation.run,visual_interpretation=gemini_generation.run,
        procedure_reasoning=gemini_generation.finalize,document_generation=document_generation.run)

class GeminiRunner(Runner):
    pipeline_generation=GENERATION
    def __init__(self,engine=None,output=None,stages=None,client_factory=Gemini):
        super().__init__(engine,output,stages or active_stages(),client_factory)

    def execute(self,job_id):
        workspace=self.output/job_id;marker=workspace/'pipeline_generation.json'
        if (workspace/'execution.json').exists() and (not marker.exists() or read(marker).get('generation')!=GENERATION):
            raise PipelineError('Historical job requires its preserved pipeline; hybrid development generations cannot be mixed.')
        # This development runner must never take over a formal evaluation upload.
        with Session(self.engine) as session:
            job=session.get(ProcessingJob,job_id)
            if re.match(r'^EvaluationVideo\d+',job.video.original_filename,re.I):
                raise PipelineError('Formal evaluation videos cannot run in the hybrid DEVELOPMENT path.')
        save(marker,dict(generation=GENERATION))
        return super().execute(job_id)

    def restore_context(self,ctx,count,actual):
        super().restore_context(ctx,count,actual)
        if count:ctx.data['frame_selection']=read(ctx.workspace/'discovery/frame_selection.json')
        if count>=2:ctx.data['tool_candidates']=read(ctx.workspace/'hand_object_detection/object_hand_detection.json')['tool_detection_prompts']
        if count>=5:
            artifact=read(ctx.workspace/'semantic_interpretation/semantic_interpretation.json')
            ctx.data['gemini_draft']=artifact['generated_procedure']
