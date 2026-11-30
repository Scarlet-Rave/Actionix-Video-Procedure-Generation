from .video import Video
from .processing_job import ProcessingJob
from .procedure import Procedure
from .procedure_step import ProcedureStep
from .procedure_tool import ProcedureTool
from .artifact import Artifact
from .processing_unit import ProcessingUnit
from .generated_draft_save import GeneratedDraftSave
from ..database import Base

# Explicit InnoDB foreign-key behavior for both ORM initialization and SQL DDL.
for table in Base.metadata.tables.values():
    table.dialect_options['mysql'].update(engine='InnoDB', charset='utf8mb4', collate='utf8mb4_unicode_ci')

__all__ = ['Video', 'ProcessingJob', 'Procedure', 'ProcedureStep', 'ProcedureTool', 'Artifact', 'ProcessingUnit', 'GeneratedDraftSave']
