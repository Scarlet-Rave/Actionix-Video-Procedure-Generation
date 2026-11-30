"""IDs/options only: a browser cannot submit procedure wording or output paths."""
from typing import Literal
from uuid import UUID
from pydantic import Field
from .draft_procedure import DraftRequest
from .recognition import Contract


class DraftTemplateExportRequest(DraftRequest):
    template_id: UUID


class DraftTemplateExportRead(Contract):
    format: Literal['CORE_DRAFT_TEMPLATE_EXPORT_V1'] = 'CORE_DRAFT_TEMPLATE_EXPORT_V1'
    export_id: UUID
    template_id: UUID
    video_id: UUID
    filename: str = Field(pattern=r'^company_draft_[0-9a-f-]{36}_[0-9a-f-]{36}\.docx$')
    download_url: str
    step_count: int = Field(ge=1)
    review_status: Literal['draft'] = 'draft'
    human_review_required: Literal[True] = True
    draft_regenerated: Literal[True] = True


class DraftTemplateExportRecord(DraftTemplateExportRead):
    status: Literal['completed'] = 'completed'
    created_at: str
    template_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    snapshot_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    generated_draft_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    source_video_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    document_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    document_bytes: int = Field(gt=0)
