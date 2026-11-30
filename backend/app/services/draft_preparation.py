"""Deterministic source preparation and post-generation fact checks; no inference."""
from copy import deepcopy
import re
from ..schemas.video_events import EventTimeline
from ..schemas.draft_procedure import LanguageResponse, DraftProcedure
from .draft_terminology import validate_english,validate_malay,bilingual_template,LanguageValidationError


def extract_tool_target(event):
    label=event['action']['label'].strip()
    verb=event['verb']['label'].strip()
    noun=event['noun']['label'].strip()
    if not label or not verb or not noun:
        raise ValueError('Recognition action/verb/noun label is empty')
    parts=re.split(r'\s+with\s+',label,flags=re.I)
    tool=None
    if len(parts)==2 and parts[1].strip() and len(parts[1].strip())<=255:
        possible=parts[1].strip()
        if not re.search(r'\b(?:and|or|using|with)\b|[;/]',possible,re.I):
            tool=possible
    body=parts[0]
    match=re.match(r'^'+re.escape(verb)+r'\s+(.+)$',body,re.I)
    target=match.group(1).strip() if match else noun
    if not target or len(target)>512 or re.search(r'\b(?:and|or)\b|[;/]',target,re.I):
        target=noun
    return tool,target


def prepare_timeline(timeline):
    validated=EventTimeline.model_validate(timeline).model_dump(mode='json')
    rows=[]
    for index,event in enumerate(validated['events']):
        tool,target=extract_tool_target(event)
        winner=next(c for c in event['rank_support']['candidates']
                    if c['official_id']==event['action']['official_id'])
        rows.append(dict(step=index+1,event_index=event['event_index'],start=event['start'],end=event['end'],
            detected_action=deepcopy(event['action']),verb=deepcopy(event['verb']),noun=deepcopy(event['noun']),
            tool=tool,target=target,precaution=None,member_window_count=event['member_window_count'],
            support_level='multi_window' if event['member_window_count']>=2 else 'single_window',
            rank_support={k:deepcopy(winner[k]) for k in ('points','top1_count','summed_rank','rank_counts')}))
    return rows


def validate_language(data,rows):
    result=LanguageResponse.model_validate(data).model_dump(mode='json')
    if len(result['steps'])!=len(rows):
        raise ValueError('Generated step count differs from source events')
    immutable=('step','event_index','start','end','detected_action','tool','target','precaution')
    for generated,expected in zip(result['steps'],rows):
        for field in immutable:
            if generated[field]!=expected[field]:
                raise ValueError('Generated '+field+' differs at event '+str(expected['event_index']))
    # Verify ALL immutable facts before ANY wording can qualify for fallback.
    for generated,expected in zip(result['steps'],rows):
        validate_english(generated['english'],expected)
        validate_malay(generated['malay'],expected)
        for language in ('english','malay'):
            text=generated[language].strip()
            if '\n' in text or re.search(r'[.!?;].*\w',text):
                raise LanguageValidationError('Only one concise action sentence is allowed')
        if generated['english'].casefold().strip(' .')==generated['malay'].casefold().strip(' .'):
            raise LanguageValidationError('Malay translation is missing')
    return result


def trusted_template_fallback(rows):
    from .pipeline.gemma_instruction_templates import instructions, TEMPLATES, TARGET_MS
    result=[]
    for row in rows:
        try:
            english,malay=bilingual_template(row)
        except ValueError:
            canonical=row['verb']['label'].upper()
            if canonical not in TEMPLATES or canonical=='UNDETERMINED' or row['target'] not in TARGET_MS or row['tool'] not in (None,'handheld tool'):
                raise ValueError('No supported deterministic bilingual template at event '+str(row['event_index'])+
                                 ': '+row['detected_action']['label']) from None
            english,malay=instructions(canonical,row['tool'] or '',row['target'])
        generated={k:deepcopy(row[k]) for k in ('step','event_index','start','end','detected_action','tool','target','precaution')}
        generated.update(english=english,malay=malay)
        result.append(generated)
    # The old generic templates may not preserve a particular fine action label:
    # the SAME strict checker must accept every fallback step, or no draft exists.
    return validate_language(dict(format='CORE_DRAFT_PROCEDURE_V1',steps=result),rows)


def assemble_draft(timeline,rows,response,generation,*,organization_enabled=False):
    if rows!=prepare_timeline(timeline):
        raise ValueError('Prepared language evidence changed from source timeline')
    accepted=validate_language(response,rows)
    steps=[]
    for event,row,generated in zip(timeline['events'],rows,accepted['steps']):
        steps.append(dict(**generated,support_level=row['support_level'],
            evidence=dict(member_window_indices=deepcopy(event['member_window_indices']),
                member_window_count=event['member_window_count'],source=event['source'],
                rank_support=deepcopy(event['rank_support']))))
    result=dict(format='CORE_DRAFT_PROCEDURE_V1',language='bilingual',review_status='draft',
        video=deepcopy(timeline['video']),source_timeline_format=timeline['format'],
        scan_policy=deepcopy(timeline['scan_policy']),source_events=deepcopy(timeline['events']),
        steps=steps,generation=generation,integrity=dict(recognition_events_preserved=True,
            event_order_preserved=True,timestamps_preserved=True,LLM_used_for_recognition=False,
            LLM_used_for_language_generation=generation['mode']=='ollama_language_only',GT_used=False,
            training=False,database_records_created=False,files_written=False,human_language_review_required=True))
    if organization_enabled:
        from .draft_organization import organize
        result=organize(result,timeline.get('raw_scan'))
    DraftProcedure.model_validate(result)
    return result

