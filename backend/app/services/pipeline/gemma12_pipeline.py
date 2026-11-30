"""Default local Gemma 12B development runner with isolated generation history."""
import re
from sqlalchemy.orm import Session
from ...models import ProcessingJob
from .common import PipelineError,read,save
from .orchestrator import Runner
from .gemma12_config import GENERATION
from .gemma12_client import Gemma12
from .qwen_deepseek_pipeline import prepare,detector_setup
from . import hoi_evidence,motion_segmentation,document_generation,gemma12_generation

def active_stages():return dict(object_discovery=prepare,hand_object_detection=detector_setup,hoi_evidence=hoi_evidence.run,
    motion_segmentation=motion_segmentation.run,visual_interpretation=gemma12_generation.run,
    procedure_reasoning=gemma12_generation.finalize,document_generation=document_generation.run)

class Gemma12Runner(Runner):
    pipeline_generation=GENERATION
    def __init__(self,engine=None,output=None,stages=None,client_factory=Gemma12):
        super().__init__(engine,output,stages or active_stages(),client_factory)
    def execute(self,job_id):
        folder=self.output/job_id;marker=folder/'pipeline_generation.json'
        if (folder/'execution.json').exists() and (not marker.exists() or read(marker).get('generation')!=GENERATION):
            raise PipelineError('Historical job requires its preserved generation; cannot resume under Gemma 12B.')
        with Session(self.engine) as session:
            job=session.get(ProcessingJob,job_id)
            if re.match(r'^EvaluationVideo\d+',job.video.original_filename,re.I):
                raise PipelineError('Formal evaluation video cannot run in Gemma 12B DEVELOPMENT mode.')
        save(marker,dict(generation=GENERATION));return super().execute(job_id)
    def restore_context(self,ctx,count,actual):
        super().restore_context(ctx,count,actual)
        if count:ctx.data['frame_selection']=read(ctx.workspace/'discovery/frame_selection.json')
        if count>=2:ctx.data['tool_candidates']=read(ctx.workspace/'hand_object_detection/object_hand_detection.json')['tool_detection_prompts']
        if count>=5:ctx.data['gemma12_draft']=read(ctx.workspace/'semantic_interpretation/semantic_interpretation.json')['generated_procedure']
