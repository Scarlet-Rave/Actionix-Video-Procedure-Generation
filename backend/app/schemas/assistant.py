"""Procedure-scoped assistant API; no writable procedure fields or history."""
from typing import Literal
from uuid import UUID
from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator
from .recognition import Finite


class PreviewVideo(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    video_id: UUID
    filename: str = Field(min_length=1, max_length=255)
    duration_seconds: Finite | None = Field(default=None, gt=0)

    @model_validator(mode='after')
    def basename_only(self):
        if any(char in self.filename for char in ('/', '\\', '\x00')):
            raise ValueError('Only the original filename is allowed, not a path')
        return self


class PreviewStep(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    step: StrictInt = Field(ge=1)
    start: Finite = Field(ge=0)
    end: Finite = Field(gt=0)
    english: str = Field(min_length=1, max_length=600)
    malay: str = Field(min_length=1, max_length=600)
    tool: str | None = Field(default=None, max_length=255)
    target: str = Field(min_length=1, max_length=512)
    precaution: str | None = Field(default=None, max_length=600)

    @model_validator(mode='after')
    def interval(self):
        if self.start >= self.end:
            raise ValueError('Invalid preview step interval')
        return self


class DraftAssistantContext(BaseModel):
    model_config = ConfigDict(extra='forbid')
    video: PreviewVideo
    steps: list[PreviewStep] = Field(min_length=1, max_length=200)

    @model_validator(mode='after')
    def ordered_steps(self):
        if [step.step for step in self.steps] != list(range(1, len(self.steps) + 1)):
            raise ValueError('Preview steps must retain consecutive source order')
        if self.video.duration_seconds is not None and any(step.end > self.video.duration_seconds + .001 for step in self.steps):
            raise ValueError('Preview step exceeds video duration')
        return self


class AssistantQuestion(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    procedure_id: UUID | None = None
    question: str = Field(min_length=1, max_length=2000)
    draft_context: DraftAssistantContext | None = None
    selected_step: StrictInt | None = Field(default=None, ge=1)

    @model_validator(mode='after')
    def one_source(self):
        if self.draft_context is not None and self.procedure_id is not None:
            raise ValueError('Choose either a saved procedure or a preview')
        if self.selected_step is not None and (self.draft_context is None or self.selected_step > len(self.draft_context.steps)):
            raise ValueError('Selected step must belong to the supplied preview')
        return self


class DraftSourceReference(BaseModel):
    step_number: int | None
    start_time: float | None
    end_time: float | None


class SourceReference(BaseModel):
    procedure_id: UUID
    procedure_title: str
    review_status: str
    step_id: UUID | None
    step_number: int | None
    start_time: float | None
    end_time: float | None


class AssistantAnswer(BaseModel):
    answer: str
    sources: list[SourceReference]
    grounding_status: Literal['supported', 'not_recorded']
    review_status: str
    model: str
    retrieval_scope: Literal['procedure', 'all_procedures', 'draft_preview'] = 'procedure'
    retrieved_procedures: int = 1
    context_limited: bool = False
    draft_sources: list[DraftSourceReference] = Field(default_factory=list)
    advisory_only: bool = False
    answer_mode: Literal['llm', 'deterministic'] = 'llm'


class PreviewModelAnswer(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    answer: str = Field(min_length=1, max_length=3000)
    supported: bool
    step_numbers: list[StrictInt] = Field(max_length=200)
    cite_overview: bool


class ModelAnswer(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    answer: str = Field(min_length=1, max_length=6000)
    supported: bool
    cite_procedure: bool
    step_ids: list[str] = Field(max_length=50)
    procedure_ids: list[str] = Field(default_factory=list, max_length=3)


class AssistantProcedureOption(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    title: str
    review_status: str


class AssistantProcedureOptions(BaseModel):
    items: list[AssistantProcedureOption]
    has_more: bool
