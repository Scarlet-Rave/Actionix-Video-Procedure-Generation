"""Conservative local Qwen3-VL 8B development settings; no formal freeze edits."""
import os
from dataclasses import dataclass

MODEL='qwen3-vl:8b-instruct-q4_K_M'
MODEL_DIGEST='70e58e37beb15464e19aa903dedb2cba828b89c0fb186f75ff2738c7347b96eb'
GENERATION='qwen3-vl-8b-instruct-chunked-development-v4'
PREVIOUS_GENERATION='qwen3-vl-8b-chunked-development-v3'

@dataclass(frozen=True)
class QwenOnlyConfig:
    model:str=MODEL
    num_ctx:int=16384
    num_predict:int=4096
    keyframes_per_segment:int=2
    image_max_side:int=384
    max_images_per_request:int=6
    max_segments_per_request:int=4
    max_request_bytes:int=12000
    max_evidence_bytes:int=6000
    max_detector_labels:int=3
    estimated_vision_tokens_per_image:int=1024
    chunk_owned_seconds:float=12.0
    chunk_overlap_seconds:float=1.0
    timeout_seconds:int=1800
    target_prompt:str='object . component . assembly'
    tool_prompts:tuple=('hand tool','tool')

    @property
    def max_output_tokens(self):return self.num_predict
    @property
    def max_estimated_request_tokens(self):return self.num_ctx

    def __post_init__(self):
        from .chunk_plan import ChunkConfig
        ChunkConfig(self.chunk_owned_seconds,self.chunk_overlap_seconds)
        if self.model!=MODEL:raise ValueError('Qwen3-VL 8B development requires the exact installed model tag')
        if (self.num_ctx,self.num_predict)!=(16384,4096):
            raise ValueError('Qwen3-VL 8B fixed DEVELOPMENT limits require num_ctx=16384 and num_predict=4096; automatic reduction is forbidden')
        if not 1<=self.keyframes_per_segment<=2 or not 32<=self.image_max_side<=384:
            raise ValueError('Invalid bounded Qwen keyframe configuration')
        if not 3<=self.max_images_per_request<=6 or not 2<=self.max_segments_per_request<=4:
            raise ValueError('Invalid global Qwen sequence budget')

def settings():return QwenOnlyConfig(num_ctx=int(os.environ.get('FYP_QWEN_ONLY_NUM_CTX','16384')),
    num_predict=int(os.environ.get('FYP_QWEN_ONLY_NUM_PREDICT','4096')),
    chunk_owned_seconds=float(os.environ.get('FYP_QWEN_CHUNK_SECONDS','12')),
    chunk_overlap_seconds=float(os.environ.get('FYP_QWEN_CONTEXT_OVERLAP_SECONDS','1')))
