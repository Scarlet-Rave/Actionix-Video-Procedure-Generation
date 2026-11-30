"""Server-generated temporary draft -> registered company DOCX. No procedure writes."""
from uuid import UUID
from fastapi import APIRouter, Depends, Request, HTTPException, Header
from fastapi.responses import FileResponse
from ..database import get_session
from ..models import Video
from ..schemas.draft_template_export import DraftTemplateExportRequest,DraftTemplateExportRead
from ..services.draft_export import DraftExportError, MEDIA
from ..services import draft_template_export
from ..services.draft_export_preview import get_draft_export_preview
from ..services.draft_language import get_draft_language_client
from ..services.draft_procedure import get_draft_preview_service
from ..services.recognition_service import get_recognition_service
from .recognition import FeatureRoute,connected_operation

router=APIRouter(prefix='/recognition',tags=['draft company template exports'],route_class=FeatureRoute)


def uploaded_template_source(body:DraftTemplateExportRequest,session=Depends(get_session)):
    from ..services.video_clip_engine import resolve_uploaded_video
    try:
        source=resolve_uploaded_video(session,body.video_id)
        source['stride_seconds']=body.stride_seconds
        row=session.get(Video,str(body.video_id))
        return source,body.template_id,row.original_filename if row else None
    finally:session.rollback()


async def operation(binding,recognition,language,preview,exports,request_id=None):
    try:
        if request_id is None:return await exports.generate_template(*binding,recognition,language,preview)
        return await exports.generate_template(*binding,recognition,language,preview,request_id=request_id)
    except DraftExportError as error:raise HTTPException(error.status,str(error)) from error


@router.post('/template-export-draft-procedure',response_model=DraftTemplateExportRead)
async def export_company_draft(request:Request,binding=Depends(uploaded_template_source),
    recognition=Depends(get_recognition_service),language=Depends(get_draft_language_client),
    preview=Depends(get_draft_preview_service),exports=Depends(get_draft_export_preview),x_draft_request_id:UUID|None=Header(default=None)):
    return await connected_operation(request,operation(binding,recognition,language,preview,exports,x_draft_request_id))


@router.get('/draft-template-exports/{export_id}/download/docx')
def download_company_draft(export_id:UUID):
    try:path,filename=draft_template_export.completed_document(export_id)
    except DraftExportError as error:raise HTTPException(error.status,str(error)) from error
    return FileResponse(path,media_type=MEDIA['docx'],filename=filename)
