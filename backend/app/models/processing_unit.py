"""One durable unit table for local chunks and semantic batches (additive)."""
from datetime import datetime
from sqlalchemy import CHAR,ForeignKey,String,Integer,Text,JSON,UniqueConstraint,CheckConstraint
from sqlalchemy.orm import Mapped,mapped_column
from ..database import Base
from .common import uuid_column,TIMESTAMP,utcnow

class ProcessingUnit(Base):
    __tablename__='processing_units'
    __table_args__=(UniqueConstraint('processing_job_id','kind','unit_index',name='uq_processing_unit_owner'),
        CheckConstraint('unit_index >= 0 AND attempt_count >= 0',name='ck_processing_unit_counts'))
    id:Mapped[str]=uuid_column()
    processing_job_id:Mapped[str]=mapped_column(CHAR(36),ForeignKey('processing_jobs.id',ondelete='CASCADE'),index=True)
    kind:Mapped[str]=mapped_column(String(16))
    unit_index:Mapped[int]=mapped_column(Integer)
    status:Mapped[str]=mapped_column(String(16),default='pending')
    semantic_status:Mapped[str]=mapped_column(String(16),default='pending')
    configuration_hash:Mapped[str]=mapped_column(CHAR(64))
    input_hash:Mapped[str]=mapped_column(CHAR(64))
    specification:Mapped[dict]=mapped_column(JSON)
    metrics:Mapped[dict|None]=mapped_column(JSON)
    artifact_path:Mapped[str|None]=mapped_column(Text)
    artifact_hash:Mapped[str|None]=mapped_column(CHAR(64))
    attempt_count:Mapped[int]=mapped_column(Integer,default=0)
    error:Mapped[str|None]=mapped_column(Text)
    retry_history:Mapped[list]=mapped_column(JSON,default=list)
    created_at:Mapped[datetime]=mapped_column(TIMESTAMP,default=utcnow)
    updated_at:Mapped[datetime]=mapped_column(TIMESTAMP,default=utcnow,onupdate=utcnow)
    started_at:Mapped[datetime|None]=mapped_column(TIMESTAMP)
    completed_at:Mapped[datetime|None]=mapped_column(TIMESTAMP)
