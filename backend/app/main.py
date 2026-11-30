import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError, IntegrityError, OperationalError
from .config import get_settings
from .services.processing_timing import RecognitionTimingMiddleware
from .routers import health, videos, jobs, procedures, assistant, templates, recognition, recognition_events, recognition_draft, recognition_draft_export, recognition_template_export

@asynccontextmanager
async def lifespan(application):
    import asyncio
    from .services.pipeline.orchestrator import Worker
    from .services.recognition_service import get_recognition_service
    from .services.draft_procedure import get_draft_preview_service
    from .services.draft_tasks import get_draft_tasks
    from .services.draft_export_preview import get_draft_export_preview
    from .services.recognition_shutdown import shutdown_notification
    recognition_service = get_recognition_service()
    draft_preview = get_draft_preview_service()
    draft_tasks = get_draft_tasks()
    draft_exports = get_draft_export_preview()
    worker=Worker() if get_settings().database_configured and get_settings().pipeline_worker_enabled else None
    application.state.pipeline_worker=worker
    if worker: worker.start()
    with shutdown_notification(recognition_service), shutdown_notification(draft_preview), shutdown_notification(draft_exports), shutdown_notification(draft_tasks):
        try:
            yield
        finally:
            try:
                try:
                    try:
                        try:await draft_tasks.close()
                        finally:await draft_exports.close()
                    finally:
                        await draft_preview.close()
                finally:
                    await recognition_service.close()
            finally:
                if worker: await asyncio.to_thread(worker.stop)


app = FastAPI(title='FYP Procedure Backend', version='0.2.0', lifespan=lifespan)
app.add_middleware(RecognitionTimingMiddleware)
app.add_middleware(CORSMiddleware, allow_origins=get_settings().cors_origins,
                   allow_credentials=False, allow_methods=['GET', 'HEAD', 'POST', 'PATCH', 'PUT', 'DELETE', 'OPTIONS'], allow_headers=['Content-Type','X-Draft-Request-ID','X-Procedure-Save','X-Draft-Async','Range'])
for module in (health, videos, jobs, procedures, assistant, templates, recognition, recognition_events, recognition_draft, recognition_draft_export, recognition_template_export):
    app.include_router(module.router, prefix='/api')


@app.exception_handler(RequestValidationError)
async def invalid_request(_: Request, error: RequestValidationError):
    return JSONResponse(status_code=400, content={'detail': 'Invalid request parameters or body'})


@app.exception_handler(SQLAlchemyError)
async def database_error(_: Request, error: SQLAlchemyError):
    logging.getLogger(__name__).error('Database operation failed (%s)', type(error).__name__)
    if isinstance(error, IntegrityError):
        return JSONResponse(status_code=409, content={'detail': 'Database state conflict'})
    if isinstance(error, OperationalError):
        return JSONResponse(status_code=503, content={'detail': 'Database is unavailable'})
    return JSONResponse(status_code=500, content={'detail': 'Internal server error'})


@app.exception_handler(Exception)
async def unexpected_error(_: Request, error: Exception):
    logging.getLogger(__name__).error('Unexpected server failure (%s)', type(error).__name__)
    return JSONResponse(status_code=500, content={'detail': 'Internal server error'})
