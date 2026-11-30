from datetime import datetime
from sqlalchemy import CHAR, String, Text, JSON, ForeignKey, Enum
from sqlalchemy.orm import Mapped, mapped_column, relationship
from ..database import Base
from .common import uuid_column, TIMESTAMP, utcnow


class Procedure(Base):
    __tablename__ = 'procedures'
    id: Mapped[str] = uuid_column()
    video_id: Mapped[str] = mapped_column(CHAR(36), ForeignKey('videos.id', ondelete='CASCADE'), index=True)
    title: Mapped[str] = mapped_column(String(512))
    summary: Mapped[str] = mapped_column(Text)
    target_object: Mapped[str | None] = mapped_column(String(512))
    review_status: Mapped[str] = mapped_column(Enum('draft', 'reviewed', name='procedure_review_status'), default='draft', server_default='draft')
    reviewed_at: Mapped[datetime | None] = mapped_column(TIMESTAMP)
    source_json_path: Mapped[str | None] = mapped_column(Text)
    docx_path: Mapped[str | None] = mapped_column(Text)
    pdf_path: Mapped[str | None] = mapped_column(Text)
    supporting_transitions: Mapped[list] = mapped_column(JSON, default=list)
    unresolved_observations: Mapped[list] = mapped_column(JSON, default=list)
    import_notes: Mapped[list] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(TIMESTAMP, default=utcnow, onupdate=utcnow)
    video = relationship('Video', back_populates='procedures')
    steps = relationship('ProcedureStep', back_populates='procedure', order_by='ProcedureStep.step_number', cascade='all, delete-orphan', passive_deletes=True)
    tools = relationship('ProcedureTool', back_populates='procedure', order_by='ProcedureTool.id', cascade='all, delete-orphan', passive_deletes=True)
