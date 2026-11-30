"""One uploaded interval only. No client paths, batches, GT or model controls."""
from typing import Literal
from uuid import UUID
from pydantic import Field, JsonValue, model_validator
from .recognition import Contract, Finite, RecognitionResult, EncoderStatus


class VideoClipRequest(Contract):
    video_id: UUID
    segment_start_seconds: Finite = Field(ge=0)
    segment_end_seconds: Finite = Field(gt=0)

    @model_validator(mode='after')
    def ordered(self):
        if self.segment_start_seconds >= self.segment_end_seconds:
            raise ValueError('segment_end_seconds must be after segment_start_seconds')
        return self


class Segment(Contract):
    start: Finite
    end: Finite


class EncoderClip(Segment):
    frames: Literal[16] = 16
    target_timestamps_seconds: list[Finite] = Field(min_length=16, max_length=16)
    decoded_pts_seconds: list[Finite] = Field(min_length=16, max_length=16)
    repeated_frame_padding: list[bool] = Field(min_length=16, max_length=16)


class ClipVideo(Contract):
    video_id: UUID
    source_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    duration_seconds: Finite = Field(gt=0)


class ClipFeatureIdentity(Contract):
    verb_shape: list[int]
    action_shape: list[int]
    noun_shape: list[int]
    dtype: Literal['float32'] = 'float32'
    reconstruction_checks_passed: Literal[True]
    reconstruction: dict[str, JsonValue]
    encoder_forward_count: Literal[1]
    runtime_manifest_sha256: str
    checkpoint_sha256: str
    preprocessing_sha256: str
    precision: str

    @model_validator(mode='after')
    def exact_shapes(self):
        if (self.verb_shape,self.action_shape,self.noun_shape)!=([384],[8,384],[8,2,2,384]):
            raise ValueError('Frozen feature identity shapes differ')
        return self


class VideoClipResult(Contract):
    format: Literal['CORE_VIDEO_CLIP_RECOGNITION_V1']
    video: ClipVideo
    requested_segment: Segment
    encoder_clip: EncoderClip
    recognition: RecognitionResult
    feature_identity: ClipFeatureIdentity
    integrity: dict[str, JsonValue]


class ClipProgress(Contract):
    kind: Literal['clip_progress']
    encoder: EncoderStatus
