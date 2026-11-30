"""Window-level scan contracts. No segmentation, smoothing or SOP output."""
from typing import Literal
from uuid import UUID
from pydantic import Field, JsonValue, model_validator
from .recognition import Contract, Finite, HeadPrediction, FusedPrediction
from .video_clip import ClipVideo, Segment, EncoderClip, ClipFeatureIdentity


class VideoScanRequest(Contract):
    video_id: UUID
    stride_seconds: Finite = Field(default=1., gt=0, le=2.)


class ScanFailureDetail(Contract):
    failed_window_index: int | None = Field(ge=0)
    failed_requested_segment: Segment | None
    error_category: str = Field(min_length=1,max_length=100)
    message: str = Field(max_length=500)


class ScanPolicy(Contract):
    window_seconds: Literal[2.] = 2.
    stride_seconds: Finite = Field(gt=0, le=2.)
    overlap_seconds: Finite = Field(ge=0, lt=2.)
    window_count: int = Field(ge=1, le=10000)


class WindowPrediction(Contract):
    verb: HeadPrediction
    noun: HeadPrediction
    raw_action: HeadPrediction
    fused_action: FusedPrediction


class ScanWindow(Contract):
    window_index: int = Field(ge=0)
    requested_segment: Segment
    encoder_clip: EncoderClip
    prediction: WindowPrediction
    feature_identity: ClipFeatureIdentity


class ScanResult(Contract):
    format: Literal['CORE_VIDEO_RECOGNITION_SCAN_V1']
    video: ClipVideo
    scan_policy: ScanPolicy
    model_identity: dict[str, JsonValue]
    coverage: dict[str, JsonValue]
    windows: list[ScanWindow] = Field(min_length=1, max_length=10000)
    integrity: dict[str, JsonValue]

    @model_validator(mode='after')
    def complete_order(self):
        from ..services.video_scan import generate_windows
        expected = generate_windows(self.video.duration_seconds, self.scan_policy.stride_seconds)
        if len(expected) != self.scan_policy.window_count or len(self.windows) != len(expected):
            raise ValueError('Incomplete scan window inventory')
        if self.scan_policy.overlap_seconds != 2. - self.scan_policy.stride_seconds:
            raise ValueError('Scan overlap policy differs')
        for index, (window, interval) in enumerate(zip(self.windows, expected)):
            if window.window_index != index or window.requested_segment.model_dump() != interval:
                raise ValueError('Scan window ownership/order/interval differs')
            if window.encoder_clip.start != interval['start'] or window.encoder_clip.end != interval['end']:
                raise ValueError('Scan encoder interval differs from complete Core-compatible window')
        return self

