from fastapi import APIRouter, Request
from pydantic import BaseModel
from typing import Literal
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from ..config import get_settings
from ..database import get_engine

router = APIRouter()


@router.get('/batch-readiness')
def batch_readiness(request: Request, identity: bool = False):
    """Local batch coordinator snapshot; never loads models or starts work."""
    import os
    from ..services.draft_tasks import get_draft_tasks, generation_identity
    from ..services.draft_procedure import get_draft_preview_service
    from ..services.draft_export_preview import get_draft_export_preview
    from ..services.recognition_service import get_recognition_service
    from ..services.processing_timing import directory
    tasks = get_draft_tasks()
    result = dict(format='ACTIONIX_BATCH_READINESS_V1', pid=os.getpid(),
        legacy_worker_running=getattr(request.app.state, 'pipeline_worker', None) is not None,
        draft_request_active=tasks.active, draft_preview_busy=get_draft_preview_service().busy,
        draft_export_busy=get_draft_export_preview().busy,
        recognition=get_recognition_service().status().model_dump(mode='json'),
        output_directory=str(get_settings().output_directory.resolve()),
        timing_directory=str(directory().resolve()), draft_timeout_seconds=tasks.timeout)
    if identity:
        result['generation_identity'] = generation_identity()
    return result


class HealthRead(BaseModel):
    backend: str = 'ok'
    database: Literal['unconfigured', 'unavailable', 'ok']
    pipeline_execution_connected: bool = True
    active_pipeline: str | None = None
    pipeline_mode: str = 'development'
    pipeline_identity_verified: bool = False


def pipeline_status(request=None):
    from ..services.pipeline.pipeline_selection import generation
    from ..services.pipeline.common import PipelineError
    try:
        selected=generation()
        worker=getattr(request.app.state,'pipeline_worker',None) if request is not None else None
        running=getattr(getattr(worker,'runner',None),'pipeline_generation',None)
        # Never advertise a newly configured route as verified while a stale
        # already-created worker would execute another generation.
        return dict(active_pipeline=selected,pipeline_mode='development',
                    pipeline_identity_verified=bool(selected and running==selected))
    except (PipelineError,ValueError,RuntimeError):
        return dict(active_pipeline=None,pipeline_mode='development',pipeline_identity_verified=False)


@router.get('/health', response_model=HealthRead)
def health(request: Request = None):
    status=pipeline_status(request)
    if not get_settings().database_configured:
        return HealthRead(database='unconfigured',**status)
    try:
        with get_engine().connect() as connection:
            connection.execute(text('SELECT 1'))
        return HealthRead(database='ok',**status)
    except (SQLAlchemyError, RuntimeError):
        return HealthRead(database='unavailable',**status)
