from pathlib import Path
from uuid import UUID
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse
from sqlalchemy import select, or_, func
from sqlalchemy.orm import Session, selectinload
from ..database import get_session
from ..models import Procedure, ProcedureTool, Artifact, ProcessingJob
from ..schemas.procedure import (ProcedureRead, ProcedureDetail, ProcedurePatch, StepPatch, StepOrder,
                                 BulkProcedureDelete, ProcedureDeleteResult, ProcedureCount)
from ..services import procedure_deletion
from ..services import procedure_review as review, generated_drafts
from ..schemas.draft_procedure import GeneratedDraftSaveRequest, GeneratedDraftSaveResult
from ..services.project_paths import resolve_project_path

router = APIRouter()


def loaded_query():
    return select(Procedure).options(selectinload(Procedure.tools), selectinload(Procedure.steps))


def find_procedure(session, procedure_id, lock=False):
    query=loaded_query().where(Procedure.id == str(procedure_id))
    if lock:
        query=query.with_for_update()
    result = session.scalar(query)
    if result is None:
        raise HTTPException(404, 'Procedure not found')
    if lock:
        # The original job still owns its initial document links until it finishes.
        # Prevent a late pipeline commit from publishing stale AI documents over
        # human edits. This guard affects review requests, not pipeline execution.
        active=session.scalar(select(ProcessingJob.id).join(Artifact,
            Artifact.processing_job_id==ProcessingJob.id).where(
                Artifact.video_id==result.video_id,Artifact.artifact_type=='procedure_json',
                Artifact.file_path==result.source_json_path,
                ProcessingJob.status.in_(['queued','processing'])).limit(1))
        if active:
            raise HTTPException(409,'Wait until the producing job finishes before reviewing this procedure')
    return result


@router.get('/procedures', response_model=list[ProcedureRead])
def procedures(search: str | None = Query(None, max_length=200), limit: int = Query(50, ge=1, le=100),
               offset: int = Query(0, ge=0), session: Session = Depends(get_session)):
    query = loaded_query()
    if search:
        query = query.where(or_(Procedure.title.contains(search, autoescape=True),
            Procedure.target_object.contains(search, autoescape=True),
            Procedure.tools.any(ProcedureTool.name.contains(search, autoescape=True))))
    return [review.read(p) for p in session.scalars(query.order_by(Procedure.created_at.desc(), Procedure.id).limit(limit).offset(offset))]


@router.post('/procedures/generated-drafts', response_model=GeneratedDraftSaveResult)
def save_generated_draft(body: GeneratedDraftSaveRequest, session: Session = Depends(get_session)):
    procedure_id = generated_drafts.save(session, body.video_id, body.save_receipt)
    session.commit()
    return GeneratedDraftSaveResult(procedure_id=procedure_id)


@router.get('/procedures/count', response_model=ProcedureCount)
def count_procedures(session: Session = Depends(get_session)):
    return ProcedureCount(count=session.scalar(select(func.count()).select_from(Procedure)))


@router.delete('/procedures', response_model=ProcedureDeleteResult)
def delete_all_procedures(body: BulkProcedureDelete, session: Session = Depends(get_session)):
    ids = procedure_deletion.remove(session, expected_count=body.expected_count)
    session.commit()
    return ProcedureDeleteResult(deleted_ids=ids)


@router.delete('/procedures/{procedure_id}', response_model=ProcedureDeleteResult)
def delete_procedure(procedure_id: UUID, session: Session = Depends(get_session)):
    ids = procedure_deletion.remove(session, procedure_id=procedure_id)
    session.commit()
    return ProcedureDeleteResult(deleted_ids=ids)


@router.get('/procedures/{procedure_id}', response_model=ProcedureDetail)
def procedure(procedure_id: UUID, session: Session = Depends(get_session)):
    return review.read(find_procedure(session, procedure_id), detail=True)


def document(session, procedure_id, kind):
    result = find_procedure(session, procedure_id)
    stored = result.docx_path if kind == 'docx' else result.pdf_path
    if not stored:
        raise HTTPException(404, 'Document has not been generated')
    path = resolve_project_path(stored)
    try:
        exists = path.suffix.lower() == '.' + kind and path.is_file() and path.stat().st_size > 0
    except OSError:
        exists = False
    if not exists:
        raise HTTPException(404, 'Document not found')
    media = 'application/pdf' if kind == 'pdf' else 'application/vnd.openxmlformats-officedocument.wordprocessingml.document'
    return FileResponse(path, media_type=media, filename=f'procedure_{procedure_id}.{kind}')


@router.get('/procedures/{procedure_id}/download/docx')
def download_docx(procedure_id: UUID, session: Session = Depends(get_session)):
    return document(session, procedure_id, 'docx')


@router.get('/procedures/{procedure_id}/download/pdf')
def download_pdf(procedure_id: UUID, session: Session = Depends(get_session)):
    return document(session, procedure_id, 'pdf')


@router.patch('/procedures/{procedure_id}', response_model=ProcedureDetail)
def edit_procedure(procedure_id: UUID, body: ProcedurePatch, session: Session = Depends(get_session)):
    result=find_procedure(session,procedure_id,lock=True)
    review.edit(result,result,body.model_dump(exclude_unset=True))
    session.commit()
    return review.read(result,detail=True)


@router.patch('/procedures/{procedure_id}/steps/{step_id}', response_model=ProcedureDetail)
def edit_step(procedure_id: UUID, step_id: UUID, body: StepPatch, session: Session = Depends(get_session)):
    result=find_procedure(session,procedure_id,lock=True)
    step=next((s for s in result.steps if s.id==str(step_id)),None)
    if step is None:
        raise HTTPException(404,'Procedure step not found')
    review.edit(result,step,body.model_dump(exclude_unset=True))
    session.commit()
    return review.read(result,detail=True)


@router.put('/procedures/{procedure_id}/steps/order', response_model=ProcedureDetail)
def order_steps(procedure_id: UUID, body: StepOrder, session: Session = Depends(get_session)):
    result=find_procedure(session,procedure_id,lock=True)
    review.reorder(session,result,[str(i) for i in body.step_ids])
    session.commit()
    return review.read(result,detail=True)


@router.post('/procedures/{procedure_id}/review', response_model=ProcedureDetail)
def mark_reviewed(procedure_id: UUID, session: Session = Depends(get_session)):
    result=find_procedure(session,procedure_id,lock=True)
    review.approve(result)
    session.commit()
    return review.read(result,detail=True)


@router.post('/procedures/{procedure_id}/documents', response_model=ProcedureDetail)
def regenerate_documents(procedure_id: UUID, session: Session = Depends(get_session)):
    result=find_procedure(session,procedure_id,lock=True)
    review.regenerate(session,result)
    session.commit()
    return review.read(result,detail=True)
