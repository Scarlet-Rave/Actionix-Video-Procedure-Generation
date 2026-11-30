from typing import Literal
from uuid import UUID
from pydantic import Field
from .recognition import Contract


class DraftProgressStatus(Contract):
    request_id: UUID
    video_id: UUID
    state: Literal['processing','completed','failed','cancelled']
    phase: Literal['preparing','recognition','organizing','language','preview','completed','failed','cancelled']
    completed_windows: int = Field(ge=0,le=10000)
    total_windows: int = Field(ge=0,le=10000)
    completed_units: int = Field(ge=0,le=10003)
    total_units: int | None = Field(default=None,ge=4,le=10003)
    progress_percent: int = Field(ge=0,le=100)
    progress_basis: Literal['completed_work_units_not_elapsed_time']
