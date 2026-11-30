from fastapi import APIRouter, Depends, Query, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session
from ..database import get_session
from ..schemas.assistant import AssistantQuestion, AssistantAnswer, AssistantProcedureOptions
from ..models import Procedure
from ..services.assistant_service import answer_question, GENERATION_SLOT
from ..services.assistant_preview import answer_preview
from ..services.assistant_llm import OllamaAssistant, get_assistant_llm

router = APIRouter(tags=['assistant'])


@router.get('/assistant/procedures',response_model=AssistantProcedureOptions)
def source_options(limit:int=Query(100,ge=1,le=100),offset:int=Query(0,ge=0),session:Session=Depends(get_session)):
    # Lightweight selector metadata; no steps, inference or source-file reads.
    rows=session.execute(select(Procedure.id,Procedure.title,Procedure.review_status)
        .order_by(Procedure.title,Procedure.id).limit(limit+1).offset(offset)).mappings().all()
    return dict(items=[dict(row) for row in rows[:limit]],has_more=len(rows)>limit)


@router.post('/assistant/chat', response_model=AssistantAnswer)
def chat(body: AssistantQuestion, session: Session = Depends(get_session),
         llm: OllamaAssistant = Depends(get_assistant_llm)):
    if body.draft_context is not None:
        return answer_preview(body.draft_context, body.question, body.selected_step, llm)
    return answer_question(session,body.procedure_id,body.question,llm)


@router.post('/assistant/release')
def release(llm: OllamaAssistant = Depends(get_assistant_llm)):
    if not GENERATION_SLOT.acquire(blocking=False):
        raise HTTPException(409, 'The assistant is still answering. Wait before starting video processing.')
    try: return llm.release()
    finally: GENERATION_SLOT.release()
