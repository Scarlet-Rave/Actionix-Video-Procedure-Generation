"""Read-only retrieval, bounded generation and server-resolved citations."""
from threading import Lock
import json
import re
import logging
from time import perf_counter
from fastapi import HTTPException
from sqlalchemy import select, or_, case, func
from sqlalchemy.orm import selectinload
from ..models import Procedure, ProcedureStep, ProcedureTool, ProcessingJob
from ..schemas.assistant import AssistantAnswer, SourceReference
from .assistant_fast_paths import field_answer

NOT_RECORDED = 'That information is not recorded in this procedure.'
GENERATION_SLOT = Lock()
MAX_PROCEDURES = 3
MAX_STEPS_PER_PROCEDURE = 6
MAX_TOOLS_PER_PROCEDURE = 8
CATALOG_STEPS_PER_PROCEDURE = 2
STOP_WORDS = set('a an the is are was were be been to of on in for with and or this that these those i my me you your what which how why when where can could should would do does did please tell about show explain procedure procedures step steps recorded information available all tool tools action actions target targets use used using list have has there needed required'.split())


def retrieve_context(session, procedure_id):
    procedure = session.scalar(select(Procedure).where(Procedure.id==str(procedure_id)).options(
        selectinload(Procedure.steps), selectinload(Procedure.tools)))
    if procedure is None:
        raise HTTPException(404, 'Procedure not found')
    steps = sorted(procedure.steps, key=lambda s:s.step_number)
    context = dict(procedure_id=procedure.id, title=procedure.title, summary=procedure.summary,
                   target=procedure.target_object, review_status=procedure.review_status,
                   unresolved_observations=procedure.unresolved_observations,
                   tools=[dict(name=t.name, identity_status=t.identity_status, uncertainty=t.uncertainty) for t in procedure.tools],
                   steps=[dict(step_id=s.id, step_number=s.step_number, instruction=s.instruction,
                               action=s.action, tool=s.tool, target=s.target, start_time=s.start_time,
                               end_time=s.end_time, confidence=s.confidence_level, uncertainty=s.uncertainty) for s in steps])
    return context


def keyword_terms(question):
    return list(dict.fromkeys(word for word in re.findall(r'[^\W_]+',question.casefold())
                              if len(word)>1 and word not in STOP_WORDS))[:8]


def term_condition(term, fields):
    return or_(*(func.lower(field).contains(term, autoescape=True) for field in fields))


def step_context(step):
    return dict(step_id=step.id,step_number=step.step_number,instruction=step.instruction,
                action=step.action,tool=step.tool,target=step.target,start_time=step.start_time,
                end_time=step.end_time,confidence=step.confidence_level,uncertainty=step.uncertainty)


def is_procedure_list_question(question):
    # Identify retrieval intent, not tool/action synonyms or semantic aliases.
    return bool(re.match(r'(?:(?:which|what)\s+(?:saved\s+)?procedures\b|(?:find|list|show)\s+(?:the\s+|saved\s+|all\s+)?procedures\b)',
                         question.strip(),re.IGNORECASE))


def source_consistent_answer(answer, sources, by_procedure, by_id):
    """Never retain aggregate counts exceeding distinct validated procedure sources."""
    cited_ids = list(dict.fromkeys(str(source.procedure_id) for source in sources))
    numbers = dict(zero=0,one=1,two=2,three=3,four=4,five=5,six=6,seven=7,eight=8,nine=9,
                   ten=10,eleven=11,twelve=12,thirteen=13,fourteen=14,fifteen=15,sixteen=16,
                   seventeen=17,eighteen=18,nineteen=19,twenty=20,thirty=30,forty=40,fifty=50,
                   sixty=60,seventy=70,eighty=80,ninety=90,hundred=100,thousand=1000)
    words='|'.join(numbers)
    token = rf'(?:\d[\d,]*|(?:{words})(?:[- ](?:{words}))*)'
    claims = []
    # Includes "three procedures", "3 matching procedures", "three of the procedures"
    # and "all three", without confusing step/tool counts with procedure counts.
    for pattern in (rf'\b({token})\s+(?:(?:of\s+)?(?:the|these|those)\s+)?(?:(?:matching|retrieved|saved|relevant|listed|cited|selected)\s+)*procedures?\b',
                    rf'\ball\s+(?:of\s+(?:the\s+)?)?({token})\b'):
        for match in re.finditer(pattern,answer,re.IGNORECASE):
            word=match.group(1).lower()
            if word.replace(',','').isdigit():
                claims.append(int(word.replace(',','')))
            else:
                # Any compound number above the small retrieved-source set is unsupported.
                claims.append(sum(numbers[w] for w in re.split('[- ]',word)))
    if re.search(r'\bboth\s+(?:of\s+)?(?:(?:the|these|those|matching|retrieved|cited)\s+)*procedures\b|\bboth\s+(?:use|mention|include|record|describe|involve|show|contain)\b',answer,re.IGNORECASE):
        claims.append(2)
    # Unqualified "all procedures" must not silently describe an uncited retrieved record.
    if re.search(r'\ball\s+(?:of\s+)?(?:(?:the|these|those|retrieved|matching|saved)\s+)*procedures\b',answer,re.IGNORECASE):
        claims.append(len(by_procedure))
    if not any(count>len(cited_ids) for count in claims):
        return answer.strip()
    # Do not fabricate the missing citation or merely change "three" to "two":
    # restate only the database content actually represented by validated sources.
    lines=['Here is what the cited procedures record:']
    for pid in cited_ids:
        row=by_procedure[pid]
        lines.append('\n'+row['title']+' ('+row['review_status']+')')
        step_ids=list(dict.fromkeys(str(s.step_id) for s in sources if str(s.procedure_id)==pid and s.step_id is not None))
        if not step_ids:
            lines.append('Recorded summary: '+row['summary'])
        for sid in step_ids:
            step=by_id[sid][1]
            lines.append(f"Step {step['step_number']}: {step['instruction']}")
            if step['uncertainty']:
                lines.append('Recorded uncertainty: '+step['uncertainty'])
    return '\n'.join(lines)


def retrieve_across_procedures(session, question):
    """SQL top-k keyword retrieval. Keep whole records; explicitly limit coverage."""
    terms = keyword_terms(question)
    step_limit = CATALOG_STEPS_PER_PROCEDURE if is_procedure_list_question(question) else MAX_STEPS_PER_PROCEDURE
    step_fields = [ProcedureStep.instruction,ProcedureStep.action,ProcedureStep.tool,ProcedureStep.target]
    matches = [or_(term_condition(term,[Procedure.title,Procedure.summary,Procedure.target_object]),
                   Procedure.steps.any(term_condition(term,step_fields)),
                   Procedure.tools.any(term_condition(term,[ProcedureTool.name]))) for term in terms]
    query = select(Procedure)
    if matches:
        score = sum(case((condition,1),else_=0) for condition in matches)
        query = query.where(or_(*matches)).order_by(score.desc())
    candidates = session.scalars(query.order_by((Procedure.review_status=='reviewed').desc(),
                        Procedure.created_at.desc(),Procedure.id).limit(MAX_PROCEDURES)).all()
    context = dict(scope='all_procedures',retrieval_limited=True,
                   retrieval_note='Only relevant retrieved records are provided; this is not exhaustive library coverage. Missing data must not be invented.',
                   procedures=[])
    # Reserve room for question/schema/output in the independent LLM preflight.
    limit = max(1500,6500-len(question.encode('utf-8')))
    def fits():
        return len(json.dumps(context,ensure_ascii=False,separators=(',',':')).encode('utf-8')) <= limit
    for procedure in candidates:
        steps_query = select(ProcedureStep).where(ProcedureStep.procedure_id==procedure.id)
        if terms:
            step_score = sum(case((term_condition(term,step_fields),1),else_=0) for term in terms)
            steps_query = steps_query.order_by(step_score.desc())
        steps = session.scalars(steps_query.order_by(ProcedureStep.step_number,ProcedureStep.id).limit(step_limit)).all()
        tools = session.scalars(select(ProcedureTool).where(ProcedureTool.procedure_id==procedure.id)
                               .order_by(ProcedureTool.id).limit(MAX_TOOLS_PER_PROCEDURE)).all()
        row = dict(procedure_id=procedure.id,title=procedure.title,summary=procedure.summary,
                   target=procedure.target_object,review_status=procedure.review_status,
                   unresolved_observations=procedure.unresolved_observations,
                   tools=[dict(name=t.name,identity_status=t.identity_status,uncertainty=t.uncertainty) for t in tools],
                   steps=[],coverage_limited=True)
        context['procedures'].append(row)
        if not fits():
            context['procedures'].pop()
            continue
        # Rank determines inclusion; the final context is chronological. No field truncation.
        for step in steps:
            row['steps'].append(step_context(step))
            if not fits():row['steps'].pop()
        row['steps'].sort(key=lambda s:s['step_number'])
    if candidates and not context['procedures']:
        raise HTTPException(413,'Relevant procedure records exceed the assistant context budget. Select a specific procedure or ask a narrower question.')
    return context


def answer_question(session, procedure_id, question, llm):
    began = perf_counter()
    scoped = procedure_id is not None
    context = retrieve_context(session, procedure_id) if scoped else retrieve_across_procedures(session, question)
    logging.getLogger('uvicorn.error.assistant').info('assistant phase=context scope=%s elapsed_ms=%.1f',
        'procedure' if scoped else 'all_procedures', (perf_counter()-began)*1000)
    procedures = [context] if scoped else context['procedures']
    review_status = context['review_status'] if scoped else 'mixed'
    common = dict(review_status=review_status,model=llm.model,retrieval_scope='procedure' if scoped else 'all_procedures',
                  retrieved_procedures=len(procedures),context_limited=not scoped)
    fallback = NOT_RECORDED if scoped else 'That information is not recorded in the retrieved procedure data.'
    if not procedures:
        return AssistantAnswer(answer=fallback,sources=[],grounding_status='not_recorded',**common)
    if scoped:
        rows = [dict(step=row['step_number'], start=row['start_time'], end=row['end_time'],
                     tool=row['tool'], target=row['target'], precaution=None) for row in context['steps']]
        fast = field_answer(rows, question)
        # Saved procedures can also have overview-only tools. Do not present a
        # step-field list as a complete tool inventory when those differ.
        step_tools = {' '.join((row['tool'] or '').casefold().split()) for row in rows}
        overview_tools = {' '.join((row['name'] or '').casefold().split()) for row in context['tools']}
        if ('tool' in question.casefold() and overview_tools - step_tools) or 'precaution' in question.casefold():
            fast = None
        if fast is not None:
            logging.getLogger('uvicorn.error.assistant').info('assistant phase=fast_path scope=procedure elapsed_ms=%.1f',
                (perf_counter()-began)*1000)
            sources = [SourceReference(procedure_id=context['procedure_id'], procedure_title=context['title'],
                review_status=context['review_status'], step_id=row['step_id'], step_number=row['step_number'],
                start_time=row['start_time'], end_time=row['end_time'])
                for row in context['steps'] if row['step_number'] in fast.steps]
            return AssistantAnswer(answer=fast.text.replace('this draft', 'this saved procedure'), sources=sources,
                grounding_status='supported' if fast.supported else 'not_recorded', answer_mode='deterministic', **common)
    # Admission check only; the assistant never creates/changes jobs or worker state.
    if session.scalar(select(ProcessingJob.id).where(ProcessingJob.status.in_(['queued','processing'])).limit(1)):
        raise HTTPException(409, 'Video processing is active. Ask the assistant after processing finishes.')
    if not GENERATION_SLOT.acquire(blocking=False):
        raise HTTPException(409, 'The assistant is answering another question. Please wait.')
    try:
        generated = llm.answer(context, question)
    finally:
        GENERATION_SLOT.release()
    if not generated.supported:
        return AssistantAnswer(answer=fallback, sources=[], grounding_status='not_recorded',**common)
    by_procedure = {row['procedure_id']:row for row in procedures}
    by_id = {step['step_id']:(row,step) for row in procedures for step in row['steps']}
    metadata_ids = list(generated.procedure_ids)
    if metadata_ids and not generated.cite_procedure:
        raise HTTPException(502,'Assistant overview citations were inconsistent; no answer was accepted.')
    if generated.cite_procedure and not metadata_ids:
        if not scoped:
            raise HTTPException(502,'Assistant did not identify which retrieved procedure supports its overview claim.')
        metadata_ids = [context['procedure_id']]
    if (not generated.answer.strip() or any(sid not in by_id for sid in generated.step_ids)
            or any(pid not in by_procedure for pid in metadata_ids)
            or not (generated.step_ids or metadata_ids)):
        raise HTTPException(502, 'Assistant answer had missing or invalid source references; it was not accepted.')
    sources = []
    for pid in dict.fromkeys(metadata_ids):
        row=by_procedure[pid]
        sources.append(SourceReference(procedure_id=pid,procedure_title=row['title'],review_status=row['review_status'],
                                        step_id=None,step_number=None,start_time=None,end_time=None))
    for sid in dict.fromkeys(generated.step_ids):
        row,step = by_id[sid]
        sources.append(SourceReference(procedure_id=row['procedure_id'],procedure_title=row['title'],review_status=row['review_status'],step_id=sid,
                       step_number=step['step_number'],start_time=step['start_time'],end_time=step['end_time']))
    answer = generated.answer.strip()
    if not scoped:
        answer = source_consistent_answer(answer,sources,by_procedure,by_id)
    return AssistantAnswer(answer=answer,sources=sources,grounding_status='supported',**common)
