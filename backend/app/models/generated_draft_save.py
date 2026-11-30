from sqlalchemy import CHAR, ForeignKey
from sqlalchemy.orm import Mapped, mapped_column
from ..database import Base


class GeneratedDraftSave(Base):
    """A committed save receipt. NULL procedure_id records an intentional deletion."""

    __tablename__ = 'generated_draft_saves'
    id: Mapped[str] = mapped_column(CHAR(36), primary_key=True)
    procedure_id: Mapped[str | None] = mapped_column(
        CHAR(36), ForeignKey('procedures.id', ondelete='SET NULL'), unique=True)
