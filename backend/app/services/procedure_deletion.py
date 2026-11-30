"""Remove library rows in one transaction, retaining source and historical files."""
from uuid import UUID
from fastapi import HTTPException
from sqlalchemy import select
from ..config import get_settings
from ..models import Artifact, Procedure, ProcessingJob
from .project_paths import resolve_project_path


def remove(session, procedure_id=None, expected_count=None):
    query = select(Procedure).order_by(Procedure.id).with_for_update()
    if procedure_id is not None:
        query = query.where(Procedure.id == str(procedure_id))
    procedures = session.scalars(query).all()
    ids = [row.id for row in procedures]
    if procedure_id is not None and not ids:
        raise HTTPException(404, 'Procedure not found')
    if expected_count is not None and expected_count != len(ids):
        raise HTTPException(409, 'The library changed. Open the confirmation again to review its current size.')
    if not ids:
        return []

    active = select(ProcessingJob.id).join(Artifact, Artifact.processing_job_id == ProcessingJob.id).join(
        Procedure, (Artifact.video_id == Procedure.video_id) & (Artifact.file_path == Procedure.source_json_path)
    ).where(Artifact.artifact_type == 'procedure_json', ProcessingJob.status.in_(['queued', 'processing']))
    if procedure_id is not None:
        active = active.where(Procedure.id == str(procedure_id))
    if session.scalar(active.limit(1)) is not None:
        raise HTTPException(409, 'Wait until the producing job finishes before deleting its procedure.')

    remove_review_artifact_rows(session, {row.id: row.video_id for row in procedures})
    for row in procedures:
        session.delete(row)
    return ids


def remove_review_artifact_rows(session, owners):
    # Review exports use an explicit per-procedure directory. Legacy pipeline
    # artifacts are video/job provenance and have no exclusive procedure owner.
    review_root = (get_settings().output_directory / 'procedure_reviews').resolve()
    candidates = session.scalars(select(Artifact).where(
        Artifact.artifact_type.in_(['procedure_review_snapshot', 'docx', 'pdf']),
        Artifact.file_path.contains('procedure_reviews', autoescape=True)))
    owned = []
    for row in candidates:
        try:
            path = resolve_project_path(row.file_path).resolve()
            procedure_id, version, _ = path.relative_to(review_root).parts
            if str(UUID(version)) == version and owners.get(procedure_id) == row.video_id:
                owned.append((row, path))
        except (ValueError, OSError):
            continue
    if not owned:
        return
    shared = set()
    for row in session.execute(select(Procedure.id, Procedure.source_json_path, Procedure.docx_path, Procedure.pdf_path)):
        if row.id in owners:
            continue
        for stored in row[1:]:
            if stored:
                try:
                    shared.add(resolve_project_path(stored).resolve())
                except (ValueError, OSError):
                    continue
    for artifact, path in owned:
        if path not in shared:
            session.delete(artifact)
