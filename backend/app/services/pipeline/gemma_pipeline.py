"""Default development runner: detectors -> one Gemma stage -> validation."""
from pathlib import Path
from sqlalchemy import select
from sqlalchemy.orm import Session
from ...models import Procedure,ProcessingJob
from ..project_paths import resolve_project_path
from .orchestrator import Runner
from .common import save,read,PipelineError
from .adaptive_frame_sampling import scan_video
from .gemma_config import GENERATION,settings
from .gemma_client import Gemma
from . import gemma_generation,hoi_evidence,motion_segmentation,document_generation

def prepare(ctx):
    config=ctx.client.config;meta=ctx.data['metadata'];folder=ctx.folder('discovery')
    plan=scan_video(ctx.video,meta);ctx.data['frame_selection']=plan
    save(folder/'frame_selection.json',plan)
    meta=dict(meta,sampled_frames=[])
    # A configurable generic detector lexicon replaces LLM discovery. These
    # are search terms, never a claim that the named object exists in a video.
    discovery=dict(candidate_targets=[config.target_prompt],candidate_objects=[],candidate_tools=list(config.tool_prompts),
        source='generic detector search vocabulary; no inferred semantic identity')
    ctx.data.update(metadata=meta,discovery=discovery,target=config.target_prompt)
    save(folder/'video_metadata.json',meta)
    return [('discovery_json',save(folder/'object_discovery.json',discovery)),('frame_selection_json',folder/'frame_selection.json')]

def detector_setup(ctx):
    from .detector import Detector
    ctx.client.release();ctx.detector=Detector()
    ctx.data.update(semantic_tool='handheld tool',localization_tool='handheld tool',tool_candidates=list(ctx.client.config.tool_prompts))
    result=dict(semantic_tool_candidate='handheld tool',localization_tool_candidate='handheld tool',tool_identity_unresolved=True,
        exact_tool_identity_confirmed=False,tool_detection_prompts=list(ctx.client.config.tool_prompts),
        source='Generic search terms only; all hand/target/tool inference is performed on selected HOI frames.')
    return [('hand_object_detection_json',save(ctx.folder('hand_object_detection')/'object_hand_detection.json',result))]

def active_stages():
    # Existing generic stage keys/progress keep the public API/UI stable.
    # visual_interpretation now directly produces the bilingual procedure draft;
    # procedure_reasoning is deterministic finalization only, with no LLM call.
    return dict(object_discovery=prepare,hand_object_detection=detector_setup,hoi_evidence=hoi_evidence.run,
        motion_segmentation=motion_segmentation.run,visual_interpretation=gemma_generation.run,
        procedure_reasoning=gemma_generation.finalize,document_generation=document_generation.run)

class GemmaRunner(Runner):
    pipeline_generation=GENERATION
    def __init__(self,engine=None,output=None,client_factory=Gemma):
        super().__init__(engine,output,active_stages(),client_factory)

    def execute(self,job_id):
        workspace=self.output/job_id;marker=workspace/'pipeline_generation.json'
        if (workspace/'execution.json').exists() and (not marker.exists() or read(marker).get('generation')!=GENERATION):
            raise PipelineError('Historical job requires its preserved pipeline; development generations cannot be mixed.')
        save(marker,dict(generation=GENERATION))
        return super().execute(job_id)

    def restore_context(self,ctx,count,actual):
        super().restore_context(ctx,min(count,4),actual)
        ctx.data['frame_selection']=read(ctx.workspace/'discovery/frame_selection.json')
        if count>=2:ctx.data['tool_candidates']=read(ctx.workspace/'hand_object_detection/object_hand_detection.json')['tool_detection_prompts']
        if count>=5:ctx.data['gemma_draft']=read(ctx.workspace/'semantic_interpretation/semantic_interpretation.json')['generated_procedure']
        if count>=6:
            ctx.data['procedure_path']=ctx.workspace/'procedure/procedure.json';ctx.data['procedure']=read(ctx.data['procedure_path'])
            with Session(self.engine) as session:
                job=session.get(ProcessingJob,ctx.workspace.name)
                matches=session.scalars(select(Procedure).where(Procedure.video_id==job.video_id)).all()
                ctx.data['procedure_id']=next((p.id for p in matches if p.source_json_path and resolve_project_path(p.source_json_path).resolve()==ctx.data['procedure_path'].resolve()),None)
            if not ctx.data['procedure_id']:raise PipelineError('Validated procedure persistence is missing.')
