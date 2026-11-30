"""Separate development generation; frozen baseline settings remain untouched."""
from dataclasses import dataclass
from .qwen_only_config import QwenOnlyConfig

GENERATION='FYP-PIPELINE-DEV-2.0.0'

@dataclass(frozen=True)
class Dev2Config(QwenOnlyConfig):
    keyframe_tolerance_seconds:float=.020
    continuity_gap_seconds:float=.5
    object_motion_threshold:float=.015
    appearance_motion_threshold:float=.025
    appearance_grid_width:int=32
    appearance_grid_height:int=18

    def __post_init__(self):
        super().__post_init__()
        if not 0<=self.keyframe_tolerance_seconds<=.025 or not 0<=self.continuity_gap_seconds<=.5:
            raise ValueError('DEV-2 fallback/continuity tolerances exceed conservative limits')
        if min(self.object_motion_threshold,self.appearance_motion_threshold)<=0:
            raise ValueError('Motion thresholds must be positive')

