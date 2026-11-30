from datetime import datetime
from uuid import UUID
from pydantic import BaseModel, ConfigDict


class TemplateRead(BaseModel):
    already_uploaded: bool = False
    id: UUID
    original_filename: str
    sha256: str
    uploaded_at: datetime
    compatible: bool
    detected_placeholders: list[str]
    missing_placeholders: list[str]
    unsupported_placeholders: list[str]
    errors: list[str]
    warnings: list[str]


class TemplateExportRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    template_id: UUID


class TemplateExportRead(BaseModel):
    export_id: UUID
    procedure_id: UUID
    template_id: UUID
    template_sha256: str
    snapshot_sha256: str
    docx_sha256: str
    created_at: datetime
    download_url: str
    status: str = 'completed'
