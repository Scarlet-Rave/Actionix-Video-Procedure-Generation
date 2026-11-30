"""Conservative local Gemma 12B development settings; no formal freeze edits."""
import os
from dataclasses import dataclass

MODEL='gemma3:12b-it-q4_K_M'
MODEL_DIGEST='b92b218582c521ba287f38f1d6057dcd3c6cbff036f13cac97b5d861f5e58ec3'
GENERATION='gemma3-12b-joint-development-v1'

@dataclass(frozen=True)
class Gemma12Config:
    model:str=MODEL
    num_ctx:int=12288
    num_predict:int=2048
    keyframes_per_segment:int=2
    image_max_side:int=384
    max_images_per_request:int=6
    max_segments_per_request:int=4
    max_request_bytes:int=12000
    max_evidence_bytes:int=6000
    max_detector_labels:int=3
    estimated_vision_tokens_per_image:int=512
    timeout_seconds:int=1800
    target_prompt:str='object . component . assembly'
    tool_prompts:tuple=('hand tool','tool')

    @property
    def max_output_tokens(self):return self.num_predict
    @property
    def max_estimated_request_tokens(self):return self.num_ctx

    def __post_init__(self):
        if self.model!=MODEL:raise ValueError('Gemma 12B development requires the exact installed model tag')
        if not 4096<=self.num_ctx<=16384 or not 128<=self.num_predict<=4096 or self.num_predict>=self.num_ctx:
            raise ValueError('Invalid conservative Gemma 12B context/output limits; native 128K is not allocated')
        if not 1<=self.keyframes_per_segment<=2 or not 32<=self.image_max_side<=384:
            raise ValueError('Invalid bounded Gemma keyframe configuration')
        if not 3<=self.max_images_per_request<=6 or not 2<=self.max_segments_per_request<=4:
            raise ValueError('Invalid global Gemma sequence budget')

def settings():return Gemma12Config(num_ctx=int(os.environ.get('FYP_GEMMA12_NUM_CTX','12288')),
    num_predict=int(os.environ.get('FYP_GEMMA12_NUM_PREDICT','2048')))
