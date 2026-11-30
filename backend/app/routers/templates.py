from uuid import UUID
from fastapi import APIRouter, Depends, File, UploadFile, Response
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session
from ..database import get_session
from ..schemas.templates import TemplateRead, TemplateExportRequest, TemplateExportRead
from ..services import template_service, template_export
from .procedures import find_procedure

router=APIRouter(tags=['company templates'])


@router.post('/templates',response_model=TemplateRead,status_code=201)
def upload_template(response:Response,file:UploadFile=File(...)):
    try:
        result=template_service.register_template(file.filename,file.file.read(template_service.MAX_UPLOAD_BYTES+1))
        if result.get('already_uploaded'):response.status_code=200
        return result
    finally:file.file.close()


@router.get('/templates',response_model=list[TemplateRead])
def templates():
    return template_service.list_templates()


@router.post('/procedures/{procedure_id}/template-exports',response_model=TemplateExportRead,status_code=201)
def export_template(procedure_id:UUID,body:TemplateExportRequest,session:Session=Depends(get_session)):
    procedure=find_procedure(session,procedure_id)
    return template_export.generate_export(procedure,body.template_id)


@router.get('/procedures/{procedure_id}/template-exports/{export_id}/download/docx')
def download_template_export(procedure_id:UUID,export_id:UUID,session:Session=Depends(get_session)):
    find_procedure(session,procedure_id)
    path=template_export.completed_export(procedure_id,export_id)
    return FileResponse(path,media_type='application/vnd.openxmlformats-officedocument.wordprocessingml.document',
                        filename=f'company_procedure_{procedure_id}_{export_id}.docx')
