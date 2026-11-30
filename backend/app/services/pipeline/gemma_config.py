"""Development-only single-model settings. Historical freeze files are untouched."""
from dataclasses import dataclass
import os

MODEL='gemma3:4b-it-q4_K_M'
MODEL_DIGEST='68ceab7e468a31c988b44d5a4984a0e21f58c4f7158c6ce29c1804babac38df7'
GENERATION='gemma3-classifier-development-v1'
CANONICAL_ACTIONS=('ENGAGE','MANIPULATE','WITHDRAW','REPOSITION','TRANSITION','UNDETERMINED')

@dataclass(frozen=True)
class GemmaConfig:
    num_ctx: int = 4096
    num_predict: int = 512
    keyframes_per_segment: int = 2
    image_max_side: int = 384
    max_evidence_bytes: int = 2200
    max_text_bytes: int = 4096
    estimated_vision_tokens_per_image: int = 512
    max_detector_labels: int = 3
    target_prompt: str = 'object . component . assembly'
    tool_prompts: tuple = ('hand tool','tool')

    def __post_init__(self):
        if not 2048<=self.num_ctx<=16384 or not 128<=self.num_predict<self.num_ctx:
            raise ValueError('Invalid conservative Ministral context/output budget')
        if not 1<=self.keyframes_per_segment<=3 or not 32<=self.image_max_side<=384:
            raise ValueError('Invalid image budget')

def settings():
    return GemmaConfig(num_ctx=int(os.environ.get('FYP_GEMMA_NUM_CTX','4096')),
        num_predict=int(os.environ.get('FYP_GEMMA_NUM_PREDICT','512')))
