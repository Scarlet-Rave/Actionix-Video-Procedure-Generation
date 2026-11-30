"""Development path: adaptive detector evidence -> Qwen -> DeepSeek -> validation."""
from dataclasses import dataclass
from .orchestrator import Runner
from .common import Ollama,DEEPSEEK,PipelineError,save,read
from .adaptive_frame_sampling import scan_video
from . import hoi_evidence,motion_segmentation,visual_interpretation,procedure_reasoning,document_generation

GENERATION='adaptive-qwen-deepseek-development-v1'

@dataclass(frozen=True)
class DetectionConfig:
    # Preserve the existing development detector vocabulary without depending on
    # either inactive single-model integration's model/configuration classes.
    target_prompt:str='object . component . assembly'
    tool_prompts:tuple=('hand tool','tool')

class DevelopmentOllama(Ollama):
    config=DetectionConfig()

    def runtime_limits(self,model,tokens,attempt):
        if model==DEEPSEEK:
            from .deepseek_token_budget import NUM_CTX,NUM_PREDICT
            return NUM_CTX,NUM_PREDICT
        return super().runtime_limits(model,tokens,attempt)

    def check_request_budget(self,model,messages,folder,attempt):
        if model!=DEEPSEEK:return
        from .deepseek_token_budget import budget
        result=budget(messages)
        save(folder/f'token_budget_attempt_{attempt}.json',result)
        if not result['fits']:
            raise PipelineError(f"DeepSeek token budget exceeded before Ollama request: {result['input_tokens']} input + "
                f"{result['num_predict']} reserved output = {result['required_tokens']} tokens > num_ctx={result['num_ctx']}. Request not sent.")

def prepare(ctx):
    config=ctx.client.config;meta=ctx.data['metadata'];folder=ctx.folder('discovery')
    plan=scan_video(ctx.video,meta);ctx.data['frame_selection']=plan
    save(folder/'frame_selection.json',plan)
    meta=dict(meta,sampled_frames=[])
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
    return dict(object_discovery=prepare,hand_object_detection=detector_setup,hoi_evidence=hoi_evidence.run,
        motion_segmentation=motion_segmentation.run,visual_interpretation=visual_interpretation.run,
        procedure_reasoning=procedure_reasoning.run,document_generation=document_generation.run)

class QwenDeepSeekRunner(Runner):
    pipeline_generation=GENERATION
    def __init__(self,engine=None,output=None,client_factory=DevelopmentOllama):
        super().__init__(engine,output,active_stages(),client_factory)

    def execute(self,job_id):
        workspace=self.output/job_id;marker=workspace/'pipeline_generation.json'
        if (workspace/'execution.json').exists() and (not marker.exists() or read(marker).get('generation')!=GENERATION):
            raise PipelineError('Historical job requires its preserved pipeline; development generations cannot be mixed.')
        save(marker,dict(generation=GENERATION))
        return super().execute(job_id)

    def restore_context(self,ctx,count,actual):
        super().restore_context(ctx,count,actual)
        if count:ctx.data['frame_selection']=read(ctx.workspace/'discovery/frame_selection.json')
        if count>=2:ctx.data['tool_candidates']=read(ctx.workspace/'hand_object_detection/object_hand_detection.json')['tool_detection_prompts']
