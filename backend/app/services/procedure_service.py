import json
from pathlib import Path
from typing import Literal, Any
from uuid import uuid4
from pydantic import BaseModel, ConfigDict, Field, AliasChoices, model_validator
from sqlalchemy import select
from sqlalchemy.orm import Session
from ..models import Video, Procedure, ProcedureStep, ProcedureTool, Artifact


class InputTool(BaseModel):
    model_config = ConfigDict(extra='allow')
    name: str = Field(min_length=1, max_length=255)
    identity_status: Literal['confirmed', 'candidate', 'unresolved'] = 'candidate'
    evidence: str
    uncertainty: str = ''


class EvidencePeriod(BaseModel):
    model_config = ConfigDict(extra='allow', allow_inf_nan=False)
    start_time: float = Field(ge=0)
    end_time: float = Field(ge=0)

    @model_validator(mode='after')
    def ordered(self):
        if self.start_time > self.end_time:
            raise ValueError('Invalid evidence period')
        return self


class InputStep(BaseModel):
    model_config = ConfigDict(extra='allow', allow_inf_nan=False)
    step_number: int = Field(ge=1, strict=True)
    instruction: str = Field(min_length=1)
    action: str
    tool: str = Field(max_length=255)
    target: str = Field(max_length=512)
    start_time: float = Field(ge=0)
    end_time: float = Field(ge=0)
    confidence_level: Literal['high', 'medium', 'low']
    evidence_summary: str
    uncertainty: str
    evidence_periods: list[EvidencePeriod] = []
    instruction_en: str | None = None
    instruction_ms: str | None = None
    warnings: list[str] = Field(default_factory=list)
    target_identity_status: Literal['candidate','unresolved'] | None = None
    source_segments: list[str] | None = None
    source_semantic_groups: list[int] | None = None
    source_draft_steps: list[int] | None = None

    @model_validator(mode='after')
    def timing(self):
        if self.instruction_en is not None or self.instruction_ms is not None:
            if not self.instruction_en or not self.instruction_ms or not self.instruction_ms.strip():
                raise ValueError('Both bilingual instructions are required')
            if self.instruction_en!=self.instruction:
                raise ValueError('English instruction must match the legacy instruction field')
            from .semantic_consistency import TAGS
            if self.action not in TAGS:raise ValueError('Invalid canonical action')
        if self.end_time < self.start_time:
            raise ValueError('Step end precedes start')
        previous = self.start_time
        for period in self.evidence_periods:
            if period.start_time < previous or period.end_time > self.end_time:
                raise ValueError('Evidence periods must be ordered inside the step span')
            previous = period.end_time
        return self


class InputProcedure(BaseModel):
    model_config = ConfigDict(extra='allow')
    procedure_title: str = Field(min_length=1, max_length=512)
    procedure_summary: str = Field(min_length=1)
    target_object: str | None = Field(default=None, max_length=512)
    tools: list[InputTool]
    procedure_steps: list[InputStep] = Field(min_length=1, validation_alias=AliasChoices('procedure_steps', 'steps'))
    supporting_transitions: list[Any] = []
    unresolved_observations: list[Any] = []

    @model_validator(mode='after')
    def sequence(self):
        if [s.step_number for s in self.procedure_steps] != list(range(1, len(self.procedure_steps) + 1)):
            raise ValueError('Step numbers must be consecutive; input is not silently reordered')
        if any(b.start_time < a.end_time for a, b in zip(self.procedure_steps, self.procedure_steps[1:])):
            raise ValueError('Steps overlap or are not chronological')
        return self


def load_procedure(path: Path) -> InputProcedure:
    if path.stat().st_size > 5 * 1024 * 1024:
        raise ValueError('Procedure JSON is too large; bulk evidence belongs on disk')
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('Duplicate JSON key')
            result[key] = value
        return result
    def invalid_constant(_):
        raise ValueError('Nonstandard JSON number')
    data = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique, parse_constant=invalid_constant)
    if 'steps' in data and 'procedure_steps' in data:
        raise ValueError('Ambiguous duplicate step formats')
    return InputProcedure.model_validate(data)


def map_procedure(source: InputProcedure, video_id: str, source_path: Path) -> Procedure:
    """Pure mapping: no SQL, no semantic rewriting and no inferred target."""
    notes = [{'tool': t.name, 'note': 'identity_status absent in source; conservatively stored as candidate'}
             for t in source.tools if 'identity_status' not in t.model_fields_set]
    procedure = Procedure(id=str(uuid4()), video_id=video_id, title=source.procedure_title,
        summary=source.procedure_summary, target_object=source.target_object,
        source_json_path=str(source_path.resolve()), supporting_transitions=source.supporting_transitions,
        unresolved_observations=source.unresolved_observations, import_notes=notes)
    procedure.tools = [ProcedureTool(id=str(uuid4()), name=t.name, identity_status=t.identity_status,
        evidence=t.evidence, uncertainty=t.uncertainty) for t in source.tools]
    procedure.steps = [ProcedureStep(id=str(uuid4()), **{k:getattr(s, k) for k in (
        'step_number', 'instruction', 'action', 'tool', 'target', 'start_time', 'end_time',
        'confidence_level', 'evidence_summary', 'uncertainty')},
        evidence_periods=[p.model_dump() for p in s.evidence_periods],
        source_references=({k:getattr(s, k) for k in ('source_segments', 'source_semantic_groups', 'source_draft_steps')
                           if getattr(s, k) is not None} |
            {k:getattr(s,k) for k in ('instruction_en','instruction_ms','warnings','target_identity_status')
                if k in s.model_fields_set and getattr(s,k) is not None})) for s in source.procedure_steps]
    return procedure


def import_procedure(session: Session, video_id: str, source_path: Path) -> Procedure:
    """Caller owns commit/rollback. A row lock prevents duplicate concurrent imports."""
    source_path = source_path.resolve()
    source = load_procedure(source_path)
    video = session.scalar(select(Video).where(Video.id == video_id).with_for_update())
    if video is None:
        raise ValueError('Video record does not exist')
    if session.scalar(select(Procedure.id).where(Procedure.video_id == video_id,
                                               Procedure.source_json_path == str(source_path))):
        raise ValueError('This procedure source is already imported for the video')
    procedure = map_procedure(source, video_id, source_path)
    session.add(procedure)
    session.add(Artifact(video_id=video_id, artifact_type='procedure_json', file_path=str(source_path)))
    session.flush()
    return procedure
