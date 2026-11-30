"""Validated bilingual preview with opt-in staging for a separate save transaction."""
from fastapi import APIRouter,Depends,Request,HTTPException,Header
from uuid import UUID
import asyncio
import logging
from fastapi.responses import JSONResponse
from ..schemas.draft_progress import DraftProgressStatus
from ..database import get_session
from ..schemas.draft_procedure import DraftRequest, DraftProcedure, SaveableDraftPreview
from ..services import generated_drafts
from ..services.draft_language import get_draft_language_client,DraftLanguageError
from ..services.draft_procedure import get_draft_preview_service
from ..services.draft_tasks import get_draft_tasks
from ..services.recognition_service import get_recognition_service
from .recognition import FeatureRoute,connected_operation

router=APIRouter(prefix='/recognition',tags=['recognition diagnostics'],route_class=FeatureRoute)


def uploaded_draft_source(body:DraftRequest,session=Depends(get_session)):
    from ..services.video_clip_engine import resolve_uploaded_video
    try:
        source=resolve_uploaded_video(session,body.video_id)
        source['stride_seconds']=body.stride_seconds
        return source
    finally:
        session.rollback()


async def preview_operation(source,recognition,language,preview,request_id=None,audit=None):
    try:
        if request_id is None:return await preview.generate(source,recognition,language)
        if audit is None:return await preview.generate(source,recognition,language,request_id=request_id)
        return await preview.generate(source,recognition,language,request_id=request_id,audit=audit)
    except DraftLanguageError as error:
        raise HTTPException(error.status,str(error)) from error


@router.post('/generate-draft-procedure',response_model=DraftProcedure)
async def generate_draft(request:Request,source=Depends(uploaded_draft_source),
    recognition=Depends(get_recognition_service),language=Depends(get_draft_language_client),
    preview=Depends(get_draft_preview_service),tasks=Depends(get_draft_tasks),x_draft_async:bool=Header(default=False),
    x_draft_request_id:UUID|None=Header(default=None), x_procedure_save:bool=Header(default=False)):
    if x_draft_async:
        if x_draft_request_id is None:raise HTTPException(400,'Async draft requires X-Draft-Request-ID')
        async def operation(audit,on_progress):
            language.on_progress=on_progress
            draft=await preview_operation(source,recognition,language,preview,x_draft_request_id,audit)
            await audit('accepted_draft',draft)
            receipt=None
            if x_procedure_save:
                try:receipt=await asyncio.to_thread(generated_drafts.stage,draft)
                except OSError:logging.getLogger(__name__).warning('Could not stage generated draft receipt; task result retained')
            return SaveableDraftPreview(**DraftProcedure.model_validate(draft).model_dump(),save_receipt=receipt).model_dump(mode='json')
        job=await tasks.start(source,x_draft_request_id,operation)
        result=await tasks.view(job['request_id'],source['video_id'],preview)
        return JSONResponse(result,status_code=202 if result['state']=='processing' else 200)
    draft = await connected_operation(request,preview_operation(source,recognition,language,preview,x_draft_request_id))
    if not x_procedure_save:
        return draft
    receipt = None
    try:
        receipt = await asyncio.to_thread(generated_drafts.stage, draft)
    except OSError:
        logging.getLogger(__name__).warning('Could not stage generated draft receipt')
    payload = SaveableDraftPreview(**DraftProcedure.model_validate(draft).model_dump(), save_receipt=receipt)
    return JSONResponse(payload.model_dump(mode='json'))


@router.get('/draft-tasks/{request_id}')
async def draft_task(request_id:UUID,video_id:UUID,tasks=Depends(get_draft_tasks),preview=Depends(get_draft_preview_service)):
    return await tasks.view(request_id,video_id,preview)


@router.get('/draft-progress',response_model=DraftProgressStatus)
async def draft_progress(request_id:UUID,video_id:UUID,preview=Depends(get_draft_preview_service)):
    result=preview.progress_status(request_id,video_id)
    if result is None:raise HTTPException(404,'No progress for this generation request and video')
    return result

