from datetime import datetime
from sqlalchemy import CHAR, ForeignKey, Enum, Float, Text, CheckConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship
from ..database import Base
from .common import uuid_column, TIMESTAMP, utcnow, JOB_STATUS, STAGES


class ProcessingJob(Base):
    __tablename__ = 'processing_jobs'
    __table_args__ = (CheckConstraint('progress_percent >= 0 AND progress_percent <= 100', name='ck_job_progress'),)
    id: Mapped[str] = uuid_column()
    video_id: Mapped[str] = mapped_column(CHAR(36), ForeignKey('videos.id', ondelete='CASCADE'), index=True)
    status: Mapped[str] = mapped_column(Enum(*JOB_STATUS, name='job_status'), default='queued')
    current_stage: Mapped[str | None] = mapped_column(Enum(*STAGES, name='pipeline_stage'))
    progress_percent: Mapped[float] = mapped_column(Float, default=0)
    started_at: Mapped[datetime | None] = mapped_column(TIMESTAMP)
    completed_at: Mapped[datetime | None] = mapped_column(TIMESTAMP)
    error_message: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP, default=utcnow)
    video = relationship('Video', back_populates='processing_jobs')
    artifacts = relationship('Artifact', back_populates='processing_job', passive_deletes='all')
