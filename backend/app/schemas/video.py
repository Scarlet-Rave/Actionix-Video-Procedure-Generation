from datetime import datetime
from uuid import UUID
from typing import Literal
from pydantic import BaseModel, ConfigDict


class VideoRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    original_filename: str
    status: Literal['uploaded', 'queued', 'processing', 'completed', 'failed']
    fps: float | None
    total_frames: int | None
    width: int | None
    height: int | None
    duration_seconds: float | None
    uploaded_at: datetime
    updated_at: datetime
