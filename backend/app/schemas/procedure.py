from datetime import datetime
from typing import Literal, Any
from uuid import UUID
from pydantic import BaseModel, ConfigDict, Field, model_validator


class ToolRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    name: str
    identity_status: Literal['confirmed', 'candidate', 'unresolved']
    evidence: str
    uncertainty: str


class StepRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    step_number: int
    instruction: str
    action: str
    tool: str
    target: str
    start_time: float
    end_time: float
    confidence_level: Literal['high', 'medium', 'low'] | None
    precaution: str | None = None
    evidence_summary: str
    uncertainty: str
    evidence_periods: list[dict[str, Any]]
    source_references: dict[str, Any]
    semantic_consistency: dict[str, Any] | None = None
    review_reasons: list[str] = Field(default_factory=list)
    instruction_en: str | None = None
    instruction_ms: str | None = None
    warnings: list[str] = Field(default_factory=list)
    target_identity_status: str | None = None

    @model_validator(mode='before')
    @classmethod
    def bilingual_metadata(cls,value):
        result=dict(value) if isinstance(value,dict) else {k:getattr(value,k) for k in cls.model_fields if hasattr(value,k)}
        refs=result.get('source_references') or {}
        if refs.get('instruction_ms'):
            result['instruction_en']=result['instruction']
            current=refs.get('instruction_en')==result['instruction']
            result['instruction_ms']=refs['instruction_ms'] if current else None
            result['warnings']=list(refs.get('warnings',[]))+([] if current else ['Malay translation requires review after English edit.'])
            result['target_identity_status']=refs.get('target_identity_status')
        return result


class ProcedureRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    video_id: UUID
    title: str
    summary: str
    target_object: str | None
    review_status: Literal['draft', 'reviewed']
    reviewed_at: datetime | None
    review_recommended: bool
    review_reasons: list[str] = Field(default_factory=list)
    semantic_consistency: dict[str, Any] | None = None
    docx_available: bool
    pdf_available: bool
    created_at: datetime
    updated_at: datetime
    tools: list[ToolRead]
    steps: list[StepRead]
    supporting_transitions: list[Any]
    unresolved_observations: list[Any]

    @model_validator(mode='before')
    @classmethod
    def application_record(cls, value):
        if isinstance(value, dict):
            return value
        from ..services.project_paths import resolve_project_path
        def available(stored, suffix):
            try:
                path=resolve_project_path(stored) if stored else None
                return bool(path and path.suffix.lower()==suffix and path.is_file() and path.stat().st_size>0)
            except OSError:
                return False
        derived={'review_recommended','review_reasons','semantic_consistency','docx_available','pdf_available','original_ai','tool_resolution_evidence'}
        result={name:getattr(value,name) for name in cls.model_fields if name not in derived}
        result['review_status']=result['review_status'] or 'draft'
        from ..services.semantic_consistency import annotate
        steps=[StepRead.model_validate(step).model_dump() for step in value.steps]
        tools=[ToolRead.model_validate(tool).model_dump() for tool in value.tools]
        result['steps'],result['semantic_consistency'],result['review_reasons']=annotate(
            steps,tools,value.source_json_path,value.unresolved_observations,value.supporting_transitions)
        result.update(
            review_recommended=bool(result['review_reasons']),
            docx_available=available(value.docx_path,'.docx'),
            pdf_available=available(value.pdf_path,'.pdf'))
        return result


class EditablePatch(BaseModel):
    model_config = ConfigDict(extra='forbid')

    @model_validator(mode='after')
    def nonempty(self):
        if not self.model_fields_set:
            raise ValueError('Provide at least one editable field')
        for name in self.model_fields_set:
            if name != 'target_object' and getattr(self, name) is None:
                raise ValueError('Null is not valid for this field')
            value=getattr(self, name)
            if name in ('title', 'summary', 'instruction') and not value.strip():
                raise ValueError('Text must not be blank')
        return self


class ProcedurePatch(EditablePatch):
    title: str | None = Field(default=None, min_length=1, max_length=512)
    summary: str | None = Field(default=None, min_length=1, max_length=65535)
    target_object: str | None = Field(default=None, max_length=512)


class StepPatch(EditablePatch):
    instruction: str | None = Field(default=None, min_length=1, max_length=65535)
    action: str | None = Field(default=None, max_length=65535)
    tool: str | None = Field(default=None, max_length=255)
    target: str | None = Field(default=None, max_length=512)


class StepOrder(BaseModel):
    model_config = ConfigDict(extra='forbid')
    step_ids: list[UUID] = Field(min_length=1)


class BulkProcedureDelete(BaseModel):
    model_config = ConfigDict(extra='forbid')
    confirmation: Literal['DELETE ALL']
    expected_count: int | None = Field(default=None, ge=0, strict=True)


class ProcedureDeleteResult(BaseModel):
    deleted_ids: list[UUID]


class ProcedureCount(BaseModel):
    count: int


class ProcedureDetail(ProcedureRead):
    # Compact immutable AI wording for side-by-side human review; no disk paths.
    original_ai: dict[str, Any] | None = None
    tool_resolution_evidence: dict[str, Any] | None = None
