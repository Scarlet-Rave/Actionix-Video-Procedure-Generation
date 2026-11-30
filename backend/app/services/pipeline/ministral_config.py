"""Development-only single-model settings. Historical freeze files are untouched."""
from dataclasses import dataclass
import os

MODEL='ministral-3:3b-instruct-2512-q4_K_M'
MODEL_DIGEST='f04aa1c738f64e13c625b82ae92504fc0260fa6723b509ed1ece0fa188179b1d'
GENERATION='ministral3-development-v1'
CANONICAL_ACTIONS=('ENGAGE','MANIPULATE','WITHDRAW','REPOSITION','TRANSITION','UNDETERMINED')

@dataclass(frozen=True)
class MinistralConfig:
    num_ctx: int = 6144
    num_predict: int = 1024
    keyframes_per_segment: int = 2
    image_max_side: int = 384
    max_evidence_bytes: int = 2200
    max_text_bytes: int = 5000
    estimated_vision_tokens_per_image: int = 1024
    max_detector_labels: int = 3
    target_prompt: str = 'object . component . assembly'
    tool_prompts: tuple = ('hand tool','tool')

    def __post_init__(self):
        if not 2048<=self.num_ctx<=16384 or not 128<=self.num_predict<self.num_ctx:
            raise ValueError('Invalid conservative Ministral context/output budget')
        if not 1<=self.keyframes_per_segment<=3 or not 32<=self.image_max_side<=384:
            raise ValueError('Invalid image budget')

def settings():
    return MinistralConfig(num_ctx=int(os.environ.get('FYP_MINISTRAL_NUM_CTX','6144')),
        num_predict=int(os.environ.get('FYP_MINISTRAL_NUM_PREDICT','1024')))
