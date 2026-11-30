"""Phase 5A export request/metadata; no client paths or document content."""
from typing import Literal
from uuid import UUID
from pydantic import Field
from .draft_procedure import DraftRequest
from .recognition import Contract

DocumentFormat=Literal['docx','pdf']


class SavedDraftExportRequest(Contract):
    video_id: UUID
    save_receipt: UUID
    expected_draft_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    format: DocumentFormat = 'docx'


class DraftExportRequest(DraftRequest):
    format: DocumentFormat


class DraftExportRead(Contract):
    format: Literal['CORE_DRAFT_PROCEDURE_EXPORT_V1'] = 'CORE_DRAFT_PROCEDURE_EXPORT_V1'
    export_id: UUID
    document_format: DocumentFormat
    filename: str = Field(pattern=r'^draft_procedure_[0-9a-f-]{36}_[0-9]{8}T[0-9]{12}Z_[0-9a-f-]{36}\.(docx|pdf)$')
    download_url: str
    video_id: UUID
    step_count: int = Field(ge=1)
    review_status: Literal['draft'] = 'draft'
    human_review_required: Literal[True] = True


class DraftExportRecord(DraftExportRead):
    status: Literal['completed'] = 'completed'
    created_at: str
    document_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    draft_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    document_bytes: int = Field(gt=0)

