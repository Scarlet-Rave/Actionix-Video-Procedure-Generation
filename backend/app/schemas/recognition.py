"""Feature-only diagnostic contracts; no videos, GT, or training controls."""
from typing import Annotated, Literal
import math
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, JsonValue


def number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError('Expected a finite JSON number')
    # The frozen adapter consumes float32, not arbitrary JSON double values.
    if abs(value) > 3.4028234663852886e38:
        raise ValueError('Number exceeds finite float32 range')
    if not math.isfinite(value):
        raise ValueError('Expected a finite JSON number')
    return float(value)


Finite = Annotated[float, BeforeValidator(number), Field(allow_inf_nan=False)]
Vector = Annotated[list[Finite], Field(min_length=384, max_length=384)]
Temporal = Annotated[list[Vector], Field(min_length=8, max_length=8)]
SpatialRow = Annotated[list[Vector], Field(min_length=2, max_length=2)]
Spatial = Annotated[list[SpatialRow], Field(min_length=2, max_length=2)]
SpatialTemporal = Annotated[list[Spatial], Field(min_length=8, max_length=8)]


class Contract(BaseModel):
    model_config = ConfigDict(extra='forbid')


class RecognitionFeatures(Contract):
    verb_feature: Vector
    action_feature: Temporal
    noun_feature: SpatialTemporal


class LabelProbability(Contract):
    official_id: int
    label: str
    probability: Finite = Field(ge=0, le=1)


class HeadPrediction(LabelProbability):
    top5: list[LabelProbability] = Field(min_length=5, max_length=5)


class FusedLabel(Contract):
    official_id: int
    label: str
    verb_official_id: int
    verb_label: str
    noun_official_id: int
    noun_label: str
    score: Finite


class FusedPrediction(FusedLabel):
    top5: list[FusedLabel] = Field(min_length=5, max_length=5)


class Coverage(Contract):
    taxonomy_action_classes: Literal[1380]
    modeled_direct_action_classes: Literal[320]
    validation_coverage_reference: Finite


class RecognitionResult(Contract):
    format: Literal['CORE_BEST_HEAD_INFERENCE_V1']
    verb: HeadPrediction
    noun: HeadPrediction
    raw_action: HeadPrediction
    fused_action: FusedPrediction
    model_identity: dict[str, JsonValue]
    coverage: Coverage
    integrity: dict[str, JsonValue]


class LoadingPhaseTiming(Contract):
    calls: int = Field(ge=0)
    total_seconds: Finite = Field(ge=0)
    max_seconds: Finite = Field(ge=0)


class LoadingProgress(Contract):
    kind: Literal['loading_progress']
    phase: str = Field(min_length=1, max_length=100, pattern=r'^[a-z0-9_]+$')
    elapsed_seconds: Finite = Field(ge=0)
    phase_elapsed_seconds: Finite = Field(ge=0)
    timings: dict[str, LoadingPhaseTiming] = Field(max_length=100)


class EncoderStatus(Contract):
    state: Literal['not_loaded','loading','loaded','extracting','failed'] = 'not_loaded'
    phase: str = Field(default='not_loaded', max_length=100)
    device: Literal['cpu','cuda'] | None = None


class ScanStatus(Contract):
    state: Literal['idle','running','completed','failed'] = 'idle'
    video_id: str | None = None
    current_window: int | None = Field(default=None, ge=0)
    total_windows: int = Field(default=0, ge=0, le=10000)
    completed_windows: int = Field(default=0, ge=0, le=10000)
    progress: Finite = Field(default=0, ge=0, le=1)
    current_requested_segment: dict[str, Finite] | None = None
    last_error: dict[str, JsonValue] | None = None


class RecognitionStatus(Contract):
    format: Literal['CORE_BEST_HEAD_INFERENCE_V1'] = 'CORE_BEST_HEAD_INFERENCE_V1'
    enabled: bool
    ready: bool
    state: Literal['disabled', 'not_loaded', 'loading', 'loaded', 'inferencing', 'failed', 'timed_out', 'cancelled', 'stopped']
    device: Literal['cpu', 'cuda'] | None
    busy: bool = False
    last_error: str | None = None
    load_timeout_seconds: Finite = Field(default=180, gt=0, le=3600)
    inference_timeout_seconds: Finite = Field(default=540, gt=0, le=3600)
    loading_phase: str | None = None
    loading_elapsed_seconds: Finite = Field(default=0, ge=0)
    loading_phase_elapsed_seconds: Finite = Field(default=0, ge=0)
    loading_phase_timings: dict[str, LoadingPhaseTiming] = Field(default_factory=dict)
    encoder: EncoderStatus = Field(default_factory=EncoderStatus)
    scan: ScanStatus = Field(default_factory=ScanStatus)
    scan_timeout_seconds: Finite = Field(default=3600, gt=0, le=86400)
    verb: Literal['v2'] = 'v2'
    noun: Literal['v4'] = 'v4'
    action: Literal['v3'] = 'v3'
    modeled_action_classes: Literal[320] = 320
    taxonomy_action_classes: Literal[1380] = 1380
