"""Advisory questions about a browser-held draft; no DB, files or video access."""
import re
import logging
from time import perf_counter
from fastapi import HTTPException
from ..schemas.assistant import AssistantAnswer, DraftSourceReference
from .assistant_service import GENERATION_SLOT
from .assistant_fast_paths import field_answer, relevant_steps

log = logging.getLogger('uvicorn.error.assistant')

NOT_RECORDED = 'That information is not recorded in this draft.'


def answer_preview(draft, question, selected_step, llm):
    began = perf_counter()
    rows = [step.model_dump(mode='json') for step in draft.steps]
    common = dict(sources=[], review_status='draft', model=llm.model,
                  retrieval_scope='draft_preview', retrieved_procedures=0,
                  context_limited=False, advisory_only=True)
    fast = field_answer(rows, question)
    if fast is not None:
        sources = [DraftSourceReference(step_number=row['step'], start_time=row['start'], end_time=row['end'])
                   for row in rows if row['step'] in fast.steps]
        log.info('assistant phase=fast_path elapsed_ms=%.1f steps=%d', (perf_counter()-began)*1000, len(sources))
        return AssistantAnswer(answer=fast.text, draft_sources=sources, answer_mode='deterministic',
                               grounding_status='supported' if fast.supported else 'not_recorded', **common)
    relevant = relevant_steps(rows, question, selected_step)
    if relevant is None:
        return AssistantAnswer(answer=NOT_RECORDED, grounding_status='not_recorded', answer_mode='deterministic', **common)
    context = dict(scope='draft_preview', review_status='draft', advisory_only=True,
                   video=dict(filename=draft.video.filename, duration_seconds=draft.video.duration_seconds),
                   selected_step=selected_step, steps=relevant)
    log.info('assistant phase=context elapsed_ms=%.1f supplied_steps=%d total_steps=%d',
             (perf_counter()-began)*1000, len(relevant), len(rows))
    if not GENERATION_SLOT.acquire(blocking=False):
        raise HTTPException(409, 'The assistant is answering another question. Please wait.')
    try:
        generated = llm.answer(context, question)
    finally:
        GENERATION_SLOT.release()
    if not generated.supported:
        return AssistantAnswer(answer=NOT_RECORDED, grounding_status='not_recorded', **common)
    steps = {step['step']: step for step in relevant}
    if (not generated.answer.strip() or
            re.search(r'Traceback \(most recent|[a-z]:[\\/]|\\\\[^\s]+\\|(?:^|\s)/(?:home|Users|tmp|var|mnt|workspace|storage|backend|models|checkpoints)/', generated.answer, re.I) or
            any(number not in steps for number in generated.step_numbers) or
            not (generated.step_numbers or generated.cite_overview)):
        raise HTTPException(502, 'Assistant returned invalid preview source references; no answer was accepted.')
    sources = []
    if generated.cite_overview:
        sources.append(DraftSourceReference(step_number=None, start_time=None, end_time=None))
    for number in dict.fromkeys(generated.step_numbers):
        step = steps[number]
        sources.append(DraftSourceReference(step_number=step['step'], start_time=step['start'], end_time=step['end']))
    log.info('assistant phase=total elapsed_ms=%.1f', (perf_counter()-began)*1000)
    return AssistantAnswer(answer=generated.answer.strip(), draft_sources=sources,
                           grounding_status='supported', **common)
