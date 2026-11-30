"""Non-secret development configuration; no evaluation configuration is read/written."""
from dataclasses import dataclass
from ...config import get_settings

GENERATION='gemini-joint-development-v2'
MODEL='gemini-3.8-flash'

@dataclass(frozen=True)
class GeminiConfig:
    model:str=MODEL
    keyframes_per_segment:int=2
    image_max_side:int=768
    max_evidence_bytes:int=6000
    max_detector_labels:int=3
    max_images_per_request:int=12
    max_segments_per_request:int=6
    max_request_bytes:int=24000
    max_estimated_request_tokens:int=32768
    max_output_tokens:int=2048
    timeout_ms:int=180000
    target_prompt:str='object . component . assembly'
    tool_prompts:tuple=('hand tool','tool')

    def __post_init__(self):
        if not self.model.strip() or not 1<=self.keyframes_per_segment<=2:
            raise ValueError('Gemini requires a model and at most two keyframes per segment')
        if self.max_images_per_request<3 or self.max_segments_per_request<2 or self.max_request_bytes<1024 or self.max_estimated_request_tokens<4096:
            raise ValueError('Invalid safe joint sequence request budget')

def settings():return GeminiConfig(model=get_settings().gemini_model)
