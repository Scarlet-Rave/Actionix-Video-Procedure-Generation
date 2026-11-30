from sqlalchemy import CHAR, ForeignKey, String, Enum, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship
from ..database import Base
from .common import uuid_column, IDENTITY


class ProcedureTool(Base):
    __tablename__ = 'procedure_tools'
    id: Mapped[str] = uuid_column()
    procedure_id: Mapped[str] = mapped_column(CHAR(36), ForeignKey('procedures.id', ondelete='CASCADE'), index=True)
    name: Mapped[str] = mapped_column(String(255))
    identity_status: Mapped[str] = mapped_column(Enum(*IDENTITY, name='identity_status'))
    evidence: Mapped[str] = mapped_column(Text)
    uncertainty: Mapped[str] = mapped_column(Text)
    procedure = relationship('Procedure', back_populates='tools')
