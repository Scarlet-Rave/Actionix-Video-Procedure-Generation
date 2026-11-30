"""Company DOCX exports only. Never imports the standard document renderer."""
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4
import json
import re
from docx import Document
from docx.text.paragraph import Paragraph
from fastapi import HTTPException
from ..config import get_settings
from . import template_service as templates
from .draft_export import filesystem_path
from .processing_timing import timed


def export_root():
    return get_settings().output_directory/'template_exports'


def snapshot_procedure(procedure):
    steps=[]
    for s in sorted(procedure.steps,key=lambda x:x.step_number):
        refs=s.source_references or {}
        current=refs.get('instruction_en')==s.instruction
        steps.append(dict(step_number=s.step_number,instruction=s.instruction,action=s.action,tool=s.tool,target=s.target,
            start_time=s.start_time,end_time=s.end_time,confidence_level=s.confidence_level,
            evidence_summary=s.evidence_summary,uncertainty=s.uncertainty,evidence_periods=s.evidence_periods,
            instruction_ms=refs.get('instruction_ms') if current else None,
            warnings=list(refs.get('warnings',[]))+(['Malay translation requires review after English edit.'] if refs.get('instruction_ms') and not current else []),
            **({'organization':refs['draft_organization']} if refs.get('draft_organization') else {})))
    return dict(procedure_id=procedure.id,title=procedure.title,summary=procedure.summary,target=procedure.target_object,
        review_status=procedure.review_status,reviewed_at=procedure.reviewed_at.isoformat() if procedure.reviewed_at else None,
        updated_at=procedure.updated_at.isoformat() if procedure.updated_at else None,
        tools=[dict(name=t.name,identity_status=t.identity_status,evidence=t.evidence,uncertainty=t.uncertainty) for t in procedure.tools],
        steps=steps,supporting=procedure.supporting_transitions,unresolved=procedure.unresolved_observations)


def text(value):
    return value if isinstance(value,str) else json.dumps(value,ensure_ascii=False,sort_keys=True)


def step_review_note(step):
    """One bounded reader-facing line; full evidence stays in the saved snapshot."""
    notes=[]
    empty={'none','none.','n/a','not applicable','no uncertainty','no uncertainty.',
           'no warnings','no warnings.'}
    for value in [step.get('uncertainty'),*step.get('warnings',[])]:
        if not isinstance(value,str) or not value.strip():continue
        value=re.sub(r'\s+',' ',value).strip()
        if value.casefold() in empty:continue
        if value.startswith(('{','[')) or re.search(r'\b(?:traceback|debug|source_id|frame_index|evidence_periods)\b',value,re.I):
            value='Additional review details are recorded.'
        else:
            value=re.split(r'(?<=[.!?])\s+',value,maxsplit=1)[0]
            value=re.sub(r'^Exact\s+','',value,flags=re.I)
            value=value[:1].upper()+value[1:]
            if len(value)>100:value=value[:97].rstrip()+'…'
        # Ignore grammatical filler only, not negation or domain terms. Tool
        # and target uncertainty must remain separate statements.
        def key(note):
            return re.sub(r'\b(?:the|is|remains)\b|[.!?]','',note.casefold()).split()
        match=next((i for i,n in enumerate(notes) if key(n)==key(value)),None)
        if match is None:notes.append(value)
        elif len(value)<len(notes[match]):notes[match]=value
    return 'Review note: '+' '.join(notes[:2]) if notes else None


def content_mapping(snapshot):
    draft=snapshot.get('source_format')=='CORE_DRAFT_PROCEDURE_V1'
    scalar=dict(TITLE=snapshot['title'],SUMMARY=snapshot['summary'],TARGET=snapshot['target'] or 'Not recorded',
                REVIEW_STATUS=snapshot['review_status'].capitalize())
    blocks=dict(TOOLS=[],STEPS=[],OBSERVATIONS=[])
    for tool in snapshot['tools']:
        if draft:
            blocks['TOOLS'].append(tool['name'])
            continue
        blocks['TOOLS'] += [tool['name'],'Identity: '+tool['identity_status'],
                            'Evidence: '+tool['evidence'],'Uncertainty: '+tool['uncertainty']]
    if not blocks['TOOLS']:blocks['TOOLS']=['No tools recorded.']
    if draft:blocks['STEPS'].append('AI-generated draft — human review required')
    for s in snapshot['steps']:
        if s.get('organization'):
            from .draft_organization import details
            blocks['STEPS'].extend(details(s['organization']))
        blocks['STEPS'] += [f"Step {s['step_number']}",s['instruction']]
        if s['instruction_ms']:blocks['STEPS'].append('Malay: '+s['instruction_ms'])
        blocks['STEPS'] += ['Action: '+s['action'],'Tool: '+(s['tool'] or 'None'),'Target: '+s['target'],
            f"Evidence time: {s['start_time']:.2f}–{s['end_time']:.2f} s"]
        if s['confidence_level']:blocks['STEPS'].append('Confidence: '+s['confidence_level'])
        if draft:blocks['STEPS'].append('Precaution: '+(s.get('precaution') or 'None'))
        note=step_review_note(s)
        if note:blocks['STEPS'].append(note)
    blocks['OBSERVATIONS']=['Supporting observations (not executable steps)']
    blocks['OBSERVATIONS'] += [text(x) for x in snapshot['supporting']] or ['None recorded.']
    blocks['OBSERVATIONS'] += ['Unresolved observations']
    blocks['OBSERVATIONS'] += [text(x) for x in snapshot['unresolved']] or ['None recorded.']
    return scalar,blocks


def replace_runs(paragraph, values):
    """Replace spans from right to left; retain prefix/suffix runs and all rPr."""
    runs=paragraph.runs
    original=''.join(run.text for run in runs)
    spans=[];position=0
    for run in runs:
        spans.append((position,position+len(run.text)));position+=len(run.text)
    for match in reversed(list(templates.TAG.finditer(original))):
        key=match.group()[2:-2]
        if key not in values:continue
        first=next(i for i,(a,b) in enumerate(spans) if a<=match.start()<b)
        last=next(i for i,(a,b) in enumerate(spans) if a<match.end()<=b)
        prefix=runs[first].text[:match.start()-spans[first][0]]
        suffix=runs[last].text[match.end()-spans[last][0]:]
        runs[first].text=prefix+values[key]+(suffix if first==last else '')
        if first!=last:
            for i in range(first+1,last):runs[i].text=''
            runs[last].text=suffix


def insert_block(paragraph, lines):
    anchor=paragraph._p
    properties=deepcopy(paragraph.runs[0]._r.rPr) if paragraph.runs and paragraph.runs[0]._r.rPr is not None else None
    for line in lines:
        element=deepcopy(anchor)
        p=Paragraph(element,paragraph._parent)
        p.clear()  # preserves paragraph properties, styles, indentation and table container
        run=p.add_run(line)
        if properties is not None:run._r.insert(0,deepcopy(properties))
        anchor.addprevious(element)
    anchor.getparent().remove(anchor)


def canonical(blob):
    return templates.etree.tostring(templates.xml(blob),method='c14n')


def validate_export(original, output, expected):
    before=templates.package(original.read_bytes())
    after=templates.package(output.read_bytes())
    preserved=[]
    for name,blob in before.items():
        if (name.startswith(('word/header','word/footer','word/media/','word/theme/'))
                or name in ('word/styles.xml','word/numbering.xml','word/fontTable.xml')):
            other=after.get(name)
            equal=other is not None and (canonical(blob)==canonical(other) if name.endswith('.xml') else blob==other)
            if not equal:raise HTTPException(422,'Company template header/footer/logo/style preservation failed; no export was published.')
            preserved.append(name)
    doc=Document(output)
    paragraphs=[Paragraph(p,doc) for p in doc.element.body.iter(templates.W+'p')]
    normalize=lambda s:re.sub(r'\s+',' ',s).strip()
    rendered=normalize('\n'.join(p.text for p in paragraphs))
    missing=[line for line in expected if line and normalize(line) not in rendered]
    if missing:raise HTTPException(422,'Required procedure content was not inserted; no export was published.')
    # Original non-placeholder paragraphs must survive unchanged, including tables.
    old=templates.xml(before['word/document.xml']);new=templates.xml(after['word/document.xml'])
    static=Counter(templates.etree.tostring(p,method='c14n') for p in old.iter(templates.W+'p') if not templates.TAG.search(templates.paragraph_text(p)))
    current=Counter(templates.etree.tostring(p,method='c14n') for p in new.iter(templates.W+'p'))
    if any(current[k]<v for k,v in static.items()):
        raise HTTPException(422,'Static company text/formatting changed; no export was published.')
    return dict(validation_success=True,required_content_present=True,static_company_paragraphs_preserved=True,
                preserved_parts=preserved,missing_content=[])


def compatible_template(template_id):
    manifest,original=templates.load_template(template_id)
    compatibility=templates.inspect_template(original.read_bytes())
    if not manifest['compatible'] or not compatibility['compatible']:
        raise HTTPException(422,'This template is incompatible. Resolve its placeholder/layout errors before generating.')
    return manifest,original,compatibility


def render_snapshot(snapshot, manifest, original, compatibility, folder, output_name='company_procedure.docx'):
    """Shared renderer for trusted saved-procedure and server-generated draft snapshots."""
    folder=filesystem_path(folder)
    scalar,blocks=content_mapping(snapshot)
    templates.save_new_json(folder/'procedure_snapshot.json',snapshot)
    snapshot_hash=templates.sha(folder/'procedure_snapshot.json')
    doc=Document(original)
    # Snapshot the original paragraph list: inserted data is never interpreted as a new template.
    for element in list(doc.element.body.iter(templates.W+'p')):
        p=Paragraph(element,doc)
        key=p.text.strip()[2:-2] if p.text.strip().startswith('{{') else None
        if key in blocks and p.text.strip()=='{{'+key+'}}':insert_block(p,blocks[key])
        else:replace_runs(p,scalar)
    missing=[key for key in templates.SUPPORTED if key in compatibility['missing_placeholders']]
    if missing:
        doc.add_paragraph('Additional procedure information')
        labels=dict(SUMMARY='Procedure summary',TARGET='Main target',TOOLS='Tools',REVIEW_STATUS='Review status',OBSERVATIONS='Observations')
        for key in missing:
            doc.add_paragraph(labels.get(key,key))
            for line in blocks.get(key,[scalar.get(key,'')]):doc.add_paragraph(line)
    output=folder/output_name
    doc.save(output)
    expected=list(scalar.values())+[line for lines in blocks.values() for line in lines]
    audit=validate_export(original,output,expected)
    if templates.sha(original)!=manifest['sha256'] or templates.sha(folder/'procedure_snapshot.json')!=snapshot_hash:
        raise HTTPException(409,'Template/source snapshot changed during generation; export was not published.')
    templates.save_new_json(folder/'validation.json',audit)
    return output,snapshot_hash


@timed('document_export')
def generate_export(procedure, template_id):
    manifest,original,compatibility=compatible_template(template_id)
    snapshot=snapshot_procedure(procedure)
    export_id=str(uuid4());folder=filesystem_path(export_root()/procedure.id/export_id);folder.mkdir(parents=True,exist_ok=False)
    output,snapshot_hash=render_snapshot(snapshot,manifest,original,compatibility,folder)
    record=dict(export_id=export_id,procedure_id=procedure.id,template_id=str(template_id),template_sha256=manifest['sha256'],
                snapshot_sha256=snapshot_hash,docx_sha256=templates.sha(output),created_at=datetime.now(timezone.utc).isoformat(),
                status='completed',download_url=f'/api/procedures/{procedure.id}/template-exports/{export_id}/download/docx')
    templates.save_new_json(folder/'manifest.json',record)  # completion marker, written last
    return record


def completed_export(procedure_id, export_id):
    folder=filesystem_path(export_root()/str(UUID(str(procedure_id)))/str(UUID(str(export_id))))
    if not (folder/'manifest.json').is_file():raise HTTPException(404,'Completed company export not found.')
    record=templates.read_json(folder/'manifest.json');output=folder/'company_procedure.docx'
    if record['procedure_id']!=str(procedure_id) or record['export_id']!=str(export_id) or record['status']!='completed':
        raise HTTPException(404,'Completed company export not found.')
    if not output.is_file() or templates.sha(output)!=record['docx_sha256']:
        raise HTTPException(409,'Company export failed its integrity check.')
    return output
