from datetime import datetime
from sqlalchemy import CHAR, ForeignKey, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship
from ..database import Base
from .common import uuid_column, TIMESTAMP, utcnow


class Artifact(Base):
    __tablename__ = 'artifacts'
    id: Mapped[str] = uuid_column()
    video_id: Mapped[str] = mapped_column(CHAR(36), ForeignKey('videos.id', ondelete='CASCADE'), index=True)
    processing_job_id: Mapped[str | None] = mapped_column(CHAR(36), ForeignKey('processing_jobs.id', ondelete='SET NULL'), index=True)
    artifact_type: Mapped[str] = mapped_column(String(80))
    file_path: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP, default=utcnow)
    video = relationship('Video', back_populates='artifacts')
    processing_job = relationship('ProcessingJob', back_populates='artifacts')
