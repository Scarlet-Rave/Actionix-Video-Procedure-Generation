"""Human edits affect application rows only; evidence remains immutable."""
from pathlib import Path
import json
from uuid import uuid4
from fastapi import HTTPException
from sqlalchemy import select
from ..config import get_settings
from ..models import Artifact
from ..models.common import utcnow
from ..schemas.procedure import ProcedureRead, ProcedureDetail
from .procedure_service import load_procedure
from .generated_drafts import RECEIPT_DIRECTORY, load_receipt
from .project_paths import resolve_project_path
from .pipeline.document_generation import render_procedure
from .pipeline.common import save
from .processing_timing import timed


def read_tool_resolution_evidence(source_path):
    """Read upstream hypotheses separately from editable procedure tool records."""
    if not source_path:return None
    try:
        packet=resolve_project_path(source_path).parent/'evidence_packet.json'
        state=json.loads(packet.read_text(encoding='utf-8'))['tool_identity']
        if not isinstance(state,dict) or type(state.get('unresolved')) is not bool:return None
        if any(not isinstance(state.get(key),str) or not state[key].strip()
               for key in ('semantic_candidate','localization_candidate')):return None
        return {key:state[key] for key in ('unresolved','semantic_candidate','localization_candidate')}
    except (OSError,ValueError,KeyError,TypeError):return None


def read(procedure, detail=False):
    values=ProcedureRead.model_validate(procedure).model_dump()
    if not detail:
        return ProcedureRead.model_validate(values)
    values['original_ai']=None
    values['tool_resolution_evidence']=read_tool_resolution_evidence(procedure.source_json_path)
    if procedure.source_json_path:
        try:
            source_path = resolve_project_path(procedure.source_json_path)
            if source_path.parent.name == RECEIPT_DIRECTORY:
                draft = load_receipt(source_path)
                if str(draft.video.video_id) == procedure.video_id and source_path.stem == procedure.id:
                    values['original_ai'] = {
                        'title': None, 'summary': None, 'target_object': None, 'tools': [],
                        'steps': [{'step_number': step.step, 'instruction': step.english,
                                   'instruction_en': step.english, 'instruction_ms': step.malay,
                                   'action': step.detected_action.label, 'tool': step.tool,
                                   'target': step.target, 'start_time': step.start, 'end_time': step.end}
                                  for step in draft.steps]}
                return ProcedureDetail.model_validate(values)
            original=load_procedure(source_path)
            values['original_ai']={
                'title':original.procedure_title, 'summary':original.procedure_summary,
                'target_object':original.target_object,
                'tools':[t.model_dump(include={'name','identity_status','evidence','uncertainty'}) for t in original.tools],
                'steps':[s.model_dump(include={'step_number','instruction','action','tool','target',
                    'start_time','end_time','source_segments','source_semantic_groups','source_draft_steps',
                    'instruction_en','instruction_ms','warnings','target_identity_status'})
                    for s in original.procedure_steps]}
        except (OSError, ValueError):
            # Legacy sources may be missing; never fabricate original wording.
            pass
    return ProcedureDetail.model_validate(values)


def invalidate(procedure):
    procedure.review_status='draft'
    procedure.reviewed_at=None
    procedure.updated_at=utcnow()
    # Old versioned files/artifacts stay intact, but cannot be downloaded as current.
    procedure.docx_path=None
    procedure.pdf_path=None


def edit(procedure, obj, changes):
    if any(getattr(obj,key)!=value for key,value in changes.items()):
        for key,value in changes.items():
            setattr(obj,key,value)
        invalidate(procedure)


def reorder(session, procedure, ids):
    steps={s.id:s for s in procedure.steps}
    if len(ids)!=len(set(ids)) or len(ids)!=len(steps) or set(ids)!=set(steps):
        raise HTTPException(400,'Include every procedure step exactly once and no foreign steps')
    if ids==[s.id for s in procedure.steps]:
        return
    # MySQL unique constraints are immediate. Use unused positive numbers first;
    # a single transaction makes the swap invisible and safe for readers.
    offset=max(s.step_number for s in steps.values())+len(steps)
    for index,step in enumerate(steps.values(),1):
        step.step_number=offset+index
    session.flush()
    for index,step_id in enumerate(ids,1):
        steps[step_id].step_number=index
    session.flush()
    procedure.steps.sort(key=lambda step:step.step_number)
    invalidate(procedure)


def approve(procedure):
    if procedure.review_status!='reviewed':
        procedure.review_status='reviewed'
        procedure.reviewed_at=utcnow()
        procedure.updated_at=utcnow()
        # Regenerate documents to include the new review state.
        procedure.docx_path=None
        procedure.pdf_path=None


@timed('document_export')
def regenerate(session, procedure):
    # A fresh UUID version avoids overwriting either AI artifacts or earlier reviews.
    folder=get_settings().output_directory/'procedure_reviews'/procedure.id/str(uuid4())
    snapshot=dict(procedure_title=procedure.title,procedure_summary=procedure.summary,
        target_object=procedure.target_object,
        tools=[dict(name=t.name,identity_status=t.identity_status,evidence=t.evidence,uncertainty=t.uncertainty)
            for t in procedure.tools],
        procedure_steps=[dict(step_number=s.step_number,instruction=s.instruction,action=s.action,
            tool=s.tool,target=s.target,start_time=s.start_time,end_time=s.end_time,
            confidence_level=s.confidence_level or 'not recorded',evidence_summary=s.evidence_summary,
            uncertainty=s.uncertainty,evidence_periods=s.evidence_periods,
            **s.source_references) for s in procedure.steps],
        supporting_transitions=procedure.supporting_transitions,
        unresolved_observations=procedure.unresolved_observations,
        review_metadata=dict(procedure_id=procedure.id,review_status=procedure.review_status,
            reviewed_at=procedure.reviewed_at.isoformat() if procedure.reviewed_at else None))
    path=save(folder/'procedure_snapshot.json',snapshot)
    note='Review status: '+procedure.review_status+'. Evidence-based procedure; not ground truth.'
    documents=render_procedure(snapshot,path,folder,review_note=note)
    # Associate documents with the original producing job when that relationship exists.
    job_id=session.scalar(select(Artifact.processing_job_id).where(
        Artifact.video_id==procedure.video_id,Artifact.artifact_type=='procedure_json',
        Artifact.file_path==procedure.source_json_path,Artifact.processing_job_id.is_not(None)).limit(1))
    for kind,document in {'procedure_review_snapshot':path, **documents}.items():
        session.add(Artifact(video_id=procedure.video_id,processing_job_id=job_id,
            artifact_type=kind,file_path=str(document.resolve())))
    procedure.docx_path=str(documents['docx'].resolve())
    procedure.pdf_path=str(documents['pdf'].resolve())
    procedure.updated_at=utcnow()
    return documents
