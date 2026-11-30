from sqlalchemy import CHAR, ForeignKey, Integer, Text, String, Double, Enum, JSON, UniqueConstraint, CheckConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship
from ..database import Base
from .common import uuid_column, CONFIDENCE


class ProcedureStep(Base):
    __tablename__ = 'procedure_steps'
    __table_args__ = (UniqueConstraint('procedure_id', 'step_number', name='uq_procedure_step'),
        CheckConstraint('step_number >= 1', name='ck_step_number'),
        CheckConstraint('start_time >= 0 AND end_time >= start_time', name='ck_step_timing'))
    id: Mapped[str] = uuid_column()
    procedure_id: Mapped[str] = mapped_column(CHAR(36), ForeignKey('procedures.id', ondelete='CASCADE'), index=True)
    step_number: Mapped[int] = mapped_column(Integer)
    instruction: Mapped[str] = mapped_column(Text)
    action: Mapped[str] = mapped_column(Text)
    tool: Mapped[str] = mapped_column(String(255))
    target: Mapped[str] = mapped_column(String(512))
    start_time: Mapped[float] = mapped_column(Double)
    end_time: Mapped[float] = mapped_column(Double)
    confidence_level: Mapped[str | None] = mapped_column(Enum(*CONFIDENCE, name='confidence_level'))
    precaution: Mapped[str | None] = mapped_column(Text)
    evidence_summary: Mapped[str] = mapped_column(Text)
    uncertainty: Mapped[str] = mapped_column(Text)
    evidence_periods: Mapped[list] = mapped_column(JSON, default=list)
    source_references: Mapped[dict] = mapped_column(JSON, default=dict)
    procedure = relationship('Procedure', back_populates='steps')
