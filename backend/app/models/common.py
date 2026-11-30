from datetime import datetime, timezone
from uuid import uuid4
from sqlalchemy import CHAR, DateTime
from sqlalchemy.dialects.mysql import DATETIME
from sqlalchemy.orm import mapped_column

STATUS = ('uploaded', 'queued', 'processing', 'completed', 'failed')
JOB_STATUS = ('queued', 'processing', 'completed', 'failed')
STAGES = ('object_discovery', 'hand_object_detection', 'hoi_evidence', 'motion_segmentation',
          'visual_interpretation', 'procedure_reasoning', 'document_generation')
CONFIDENCE = ('high', 'medium', 'low')
IDENTITY = ('confirmed', 'candidate', 'unresolved')
TIMESTAMP = DateTime().with_variant(DATETIME(fsp=6), 'mysql')


def utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def uuid_column():
    return mapped_column(CHAR(36), primary_key=True, default=lambda: str(uuid4()))
