"""Phase 5A: one draft -> one atomic export; no Procedure/Step persistence."""
from uuid import UUID
from fastapi import APIRouter,Depends,Request,HTTPException,Header
from fastapi.responses import FileResponse
from ..database import get_session
from ..schemas.draft_export import DraftExportRequest,DraftExportRead,DocumentFormat,SavedDraftExportRequest
from ..services.draft_export import completed_document,MEDIA,DraftExportError
from ..services.draft_export_preview import get_draft_export_preview
from ..services.draft_language import get_draft_language_client
from ..services.draft_procedure import get_draft_preview_service
from ..services.recognition_service import get_recognition_service
from .recognition import FeatureRoute,connected_operation

router=APIRouter(prefix='/recognition',tags=['draft document exports'],route_class=FeatureRoute)


def saved_export_source(body:SavedDraftExportRequest,session=Depends(get_session)):
    from ..services.video_clip_engine import resolve_uploaded_video
    try:return resolve_uploaded_video(session,body.video_id)
    finally:session.rollback()


@router.post('/export-saved-draft-procedure',response_model=DraftExportRead)
async def export_saved_draft(request:Request,body:SavedDraftExportRequest,source=Depends(saved_export_source),
    exports=Depends(get_draft_export_preview),x_draft_request_id:UUID|None=Header(default=None)):
    async def operation():
        try:return await exports.export_saved(source,body.format,body.save_receipt,body.expected_draft_sha256,x_draft_request_id)
        except DraftExportError as error:raise HTTPException(error.status,str(error)) from error
    return await connected_operation(request,operation())


def uploaded_export_source(body:DraftExportRequest,session=Depends(get_session)):
    from ..services.video_clip_engine import resolve_uploaded_video
    try:
        source=resolve_uploaded_video(session,body.video_id)
        source['stride_seconds']=body.stride_seconds
        return source,body.format
    finally:session.rollback()


async def export_operation(binding,recognition,language,preview,exports,request_id=None):
    try:
        if request_id is None:return await exports.generate(binding[0],binding[1],recognition,language,preview)
        return await exports.generate(binding[0],binding[1],recognition,language,preview,request_id=request_id)
    except DraftExportError as error:raise HTTPException(error.status,str(error)) from error


@router.post('/export-draft-procedure',response_model=DraftExportRead)
async def export_draft(request:Request,binding=Depends(uploaded_export_source),
    recognition=Depends(get_recognition_service),language=Depends(get_draft_language_client),
    preview=Depends(get_draft_preview_service),exports=Depends(get_draft_export_preview),x_draft_request_id:UUID|None=Header(default=None)):
    return await connected_operation(request,export_operation(binding,recognition,language,preview,exports,x_draft_request_id))


@router.get('/draft-exports/{export_id}/download/{document_format}')
def download_draft(export_id:UUID,document_format:DocumentFormat):
    try:path,filename=completed_document(export_id,document_format)
    except DraftExportError as error:raise HTTPException(error.status,str(error)) from error
    return FileResponse(path,media_type=MEDIA[document_format],filename=filename)

