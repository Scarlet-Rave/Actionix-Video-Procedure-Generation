"""Non-persistent Phase 4A preview; source facts separate from wording."""
from typing import Literal
from uuid import UUID
from pydantic import Field, StrictInt, model_validator
from .recognition import Contract, Finite
from .video_scan import VideoScanRequest, ScanPolicy
from .video_clip import ClipVideo
from .video_events import OfficialLabel, CandidateEvent, RankSupport


class DraftRequest(VideoScanRequest):
    language: Literal['bilingual'] = 'bilingual'


class DetectedAction(Contract):
    official_id: StrictInt = Field(ge=0)
    label: str = Field(min_length=1,max_length=512)


class LanguageStep(Contract):
    step: StrictInt = Field(ge=1)
    event_index: StrictInt = Field(ge=0)
    start: Finite = Field(ge=0)
    end: Finite = Field(gt=0)
    detected_action: DetectedAction
    english: str = Field(min_length=1,max_length=600)
    malay: str = Field(min_length=1,max_length=600)
    tool: str | None = Field(max_length=255)
    target: str = Field(min_length=1,max_length=512)
    precaution: None

    @model_validator(mode='after')
    def nonblank(self):
        if self.start>=self.end or not self.english.strip() or not self.malay.strip() or not self.target.strip():
            raise ValueError('Invalid interval or missing bilingual wording')
        return self


class LanguageResponse(Contract):
    format: Literal['CORE_DRAFT_PROCEDURE_V1']
    steps: list[LanguageStep] = Field(min_length=1,max_length=10000)


class DraftEvidence(Contract):
    member_window_indices: list[int]
    member_window_count: int = Field(ge=1)
    source: Literal['deterministic_temporal_consensus']
    rank_support: RankSupport


class DraftStep(LanguageStep):
    support_level: Literal['single_window','multi_window']
    evidence: DraftEvidence
    organization: 'StepOrganization | None' = Field(default=None, exclude_if=lambda value: value is None)


class OrganizationReason(Contract):
    code: Literal['single_window','raw_fused_disagreement','varying_window_winners',
                  'overlapping_opposites','unsupported_fields','unclassified_role']
    message: str = Field(min_length=1,max_length=300)


class StepOrganization(Contract):
    policy: Literal['exact_target_adjacent_v1']
    role: Literal['primary_operation','supporting_observation','standalone_observation','unclassified_event']
    group_number: StrictInt = Field(ge=1)
    primary_event_index: StrictInt | None
    supporting_event_indices: list[StrictInt]
    review_reasons: list[OrganizationReason]
    metadata_unavailable: list[Literal['calibrated_confidence','raw_action_comparison','rank_support']]
    raw_fused_disagreement_window_indices: list[StrictInt]


class GenerationInfo(Contract):
    mode: Literal['ollama_language_only','trusted_existing_template_fallback','deterministic_glossary_fallback']
    model: str | None
    model_digest: str | None
    request_count: int = Field(ge=0,le=10000)  # bounded language batches, not retries
    prompt_tokens: int | None = Field(default=None,ge=0)
    output_tokens: int | None = Field(default=None,ge=0)
    done_reason: str | None = None
    fallback_reason: str | None = None


class DraftIntegrity(Contract):
    recognition_events_preserved: Literal[True] = True
    event_order_preserved: Literal[True] = True
    timestamps_preserved: Literal[True] = True
    LLM_used_for_recognition: Literal[False] = False
    LLM_used_for_language_generation: bool
    GT_used: Literal[False] = False
    training: Literal[False] = False
    database_records_created: Literal[False] = False
    files_written: Literal[False] = False
    human_language_review_required: Literal[True] = True


class DraftProcedure(Contract):
    format: Literal['CORE_DRAFT_PROCEDURE_V1']
    language: Literal['bilingual'] = 'bilingual'
    review_status: Literal['draft'] = 'draft'
    video: ClipVideo
    source_timeline_format: Literal['CORE_VIDEO_EVENT_TIMELINE_V1']
    scan_policy: ScanPolicy
    source_events: list[CandidateEvent] = Field(min_length=1,max_length=10000)
    steps: list[DraftStep] = Field(min_length=1,max_length=10000)
    generation: GenerationInfo
    integrity: DraftIntegrity

    @model_validator(mode='after')
    def immutable_sources(self):
        if len(self.steps)!=len(self.source_events):
            raise ValueError('Every event requires exactly one draft step')
        for index,(step,event) in enumerate(zip(self.steps,self.source_events)):
            if (step.step!=index+1 or step.event_index!=event.event_index
                    or step.start!=event.start or step.end!=event.end
                    or step.detected_action.model_dump()!=event.action.model_dump()):
                raise ValueError('Draft altered recognition facts/order')
            if (step.evidence.member_window_indices!=event.member_window_indices
                    or step.evidence.member_window_count!=event.member_window_count
                    or step.evidence.rank_support!=event.rank_support):
                raise ValueError('Draft altered event evidence')
            if step.support_level!=('multi_window' if event.member_window_count>=2 else 'single_window'):
                raise ValueError('Support level differs from descriptive window count')
        organized = [step.organization is not None for step in self.steps]
        if any(organized):
            if not all(organized): raise ValueError('Organization must retain every source event')
            from ..services.draft_organization import structure,REASONS
            expected = structure([e.model_dump() for e in self.source_events], [s.model_dump() for s in self.steps])
            for step,event in zip(self.steps,self.source_events):
                actual = step.organization.model_dump()
                if any(actual[k] != value for k,value in expected[event.event_index].items()):
                    raise ValueError('Organization changed source membership or inferred an unsupported relationship')
                indices=step.organization.raw_fused_disagreement_window_indices
                if len(indices)!=len(set(indices)) or not set(indices)<=set(event.member_window_indices):
                    raise ValueError('Review comparison refers to another source event')
                for reason in step.organization.review_reasons:
                    if reason.message != REASONS[reason.code]: raise ValueError('Unknown review explanation')
        return self



class SaveableDraftPreview(DraftProcedure):
    save_receipt: UUID | None = None


class GeneratedDraftSaveRequest(Contract):
    video_id: UUID
    save_receipt: UUID


class GeneratedDraftSaveResult(Contract):
    procedure_id: UUID
