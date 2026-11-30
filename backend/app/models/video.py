from sqlalchemy import String, Text, Double, Integer, Enum
from sqlalchemy.orm import Mapped, mapped_column, relationship
from ..database import Base
from .common import uuid_column, TIMESTAMP, utcnow, STATUS
from datetime import datetime


class Video(Base):
    __tablename__ = 'videos'
    id: Mapped[str] = uuid_column()
    original_filename: Mapped[str] = mapped_column(String(255))
    stored_filename: Mapped[str] = mapped_column(String(255), unique=True)
    file_path: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Enum(*STATUS, name='video_status'), default='uploaded')
    fps: Mapped[float | None] = mapped_column(Double)
    total_frames: Mapped[int | None] = mapped_column(Integer)
    width: Mapped[int | None] = mapped_column(Integer)
    height: Mapped[int | None] = mapped_column(Integer)
    duration_seconds: Mapped[float | None] = mapped_column(Double)
    uploaded_at: Mapped[datetime] = mapped_column(TIMESTAMP, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(TIMESTAMP, default=utcnow, onupdate=utcnow)
    processing_jobs = relationship('ProcessingJob', back_populates='video', cascade='all, delete-orphan', passive_deletes=True)
    procedures = relationship('Procedure', back_populates='video', cascade='all, delete-orphan', passive_deletes=True)
    artifacts = relationship('Artifact', back_populates='video', cascade='all, delete-orphan', passive_deletes=True)
