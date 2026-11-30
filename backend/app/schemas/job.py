from datetime import datetime
from uuid import UUID
from typing import Literal
from pydantic import BaseModel, ConfigDict


class JobRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    video_id: UUID
    status: Literal['queued', 'processing', 'completed', 'failed']
    current_stage: str | None
    progress_percent: float
    started_at: datetime | None
    completed_at: datetime | None
    created_at: datetime
    pipeline_execution_connected: bool = True
    execution_note: str = 'Jobs run sequentially through the local background worker.'
    error_message: str | None = None
    procedure_id: UUID | None = None
    progress_detail: str | None = None
    pipeline_generation: str | None = None
    pipeline_mode: str | None = None
