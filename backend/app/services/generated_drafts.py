"""Stage trusted preview output independently of MySQL and save it once."""
import os
from pathlib import Path, PureWindowsPath
from uuid import UUID, uuid4
from fastapi import HTTPException
from sqlalchemy import select
from ..config import get_settings
from ..models import GeneratedDraftSave, Procedure, ProcedureStep, ProcedureTool, Video
from ..schemas.draft_procedure import DraftProcedure

RECEIPT_DIRECTORY = 'generated_draft_receipts'


def receipt_path(receipt_id):
    return get_settings().output_directory / RECEIPT_DIRECTORY / f'{UUID(str(receipt_id))}.json'


def stage(draft):
    draft = DraftProcedure.model_validate(draft)
    receipt_id = uuid4()
    path = receipt_path(receipt_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    try:
        with temporary.open('x', encoding='utf-8') as file:
            file.write(draft.model_dump_json())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return receipt_id


def load_receipt(path):
    return DraftProcedure.model_validate_json(path.read_bytes())


def map_draft(draft, video, path, receipt_id):
    stem = PureWindowsPath(video.original_filename).stem.strip() or 'Uploaded video'
    suffix = ' — Generated Procedure'
    targets = {step.target for step in draft.steps}
    procedure = Procedure(id=receipt_id, video_id=video.id, title=stem[:512 - len(suffix)] + suffix,
        summary='Bilingual draft generated from the uploaded source video. Human review required.',
        target_object=next(iter(targets)) if len(targets) == 1 else None,
        source_json_path=str(path.resolve()), review_status='draft')
    procedure.steps = [ProcedureStep(step_number=step.step, instruction=step.english,
        action=step.detected_action.label, tool=step.tool or '', target=step.target,
        start_time=step.start, end_time=step.end, precaution=step.precaution, confidence_level=None,
        evidence_summary=f'{step.evidence.member_window_count} recognition window(s) support this event.',
        uncertainty=('Needs verification: '+' '.join(r.message for r in step.organization.review_reasons)
                     if step.organization and step.organization.review_reasons else ''), evidence_periods=[],
        source_references={'instruction_en': step.english, 'instruction_ms': step.malay,
            'draft_event_index': step.event_index, 'draft_support_level': step.support_level,
            'draft_recognition_evidence': step.evidence.model_dump(mode='json'),
            'detected_action': step.detected_action.model_dump(mode='json'),
            **organization_references(step)})
        for step in draft.steps]
    procedure.tools = [ProcedureTool(name=tool, identity_status='candidate',
        evidence='Named in the generated draft.', uncertainty='Exact identity requires human review.')
        for tool in dict.fromkeys(step.tool for step in draft.steps if step.tool)]
    return procedure


def organization_references(step):
    if step.organization is None: return {}
    from .draft_organization import details
    meta=step.organization.model_dump(mode='json')
    return dict(draft_organization=meta,warnings=details(meta))


def save(session, video_id, receipt_id):
    path = receipt_path(receipt_id)
    try:
        draft = load_receipt(path)
    except FileNotFoundError as error:
        raise HTTPException(404, 'Generated draft receipt not found') from error
    except (OSError, ValueError) as error:
        raise HTTPException(409, 'Generated draft receipt could not be verified') from error
    if draft.video.video_id != video_id or any(step.end > draft.video.duration_seconds + .001 for step in draft.steps):
        raise HTTPException(409, 'Generated draft does not match the uploaded video or its duration')
    # Same-video requests serialize on the existing owner row. The primary key
    # is a second guard, and a committed receipt survives intentional deletion.
    video = session.scalar(select(Video).where(Video.id == str(video_id)).with_for_update())
    if video is None:
        raise HTTPException(404, 'Source video not found')
    key = str(receipt_id)
    existing = session.get(GeneratedDraftSave, key, with_for_update=True)
    if existing:
        if existing.procedure_id is None:
            raise HTTPException(410, 'This saved procedure was deleted')
        return existing.procedure_id
    procedure = map_draft(draft, video, path, key)
    session.add(procedure)
    session.flush()
    session.add(GeneratedDraftSave(id=key, procedure_id=procedure.id))
    return procedure.id
