"""Company formatting of trusted server drafts; no SQL writes or model execution here."""
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path, PureWindowsPath
from threading import Event
from uuid import UUID, uuid4
from .processing_timing import timed
from fastapi import HTTPException
from ..config import get_settings
from ..schemas.draft_procedure import DraftProcedure
from ..schemas.draft_template_export import DraftTemplateExportRead, DraftTemplateExportRecord
from . import template_export, template_service as templates
from .draft_export import filesystem_path, contained, publish_new, DraftExportError

LOG=logging.getLogger(__name__)


def snapshot_draft(draft, filename=None):
    source=DraftProcedure.model_validate(draft).model_dump(mode='json')
    title=PureWindowsPath(filename).stem if filename else ''
    # No semantic process title/summary/main target is inferred from the filename or steps.
    tools=[];seen=set()
    for step in source['steps']:
        tool=step['tool']
        if tool and tool.strip() and tool.strip().casefold()!='none' and tool.strip().casefold() not in seen:
            seen.add(tool.strip().casefold());tools.append(dict(name=tool))
    snapshot=dict(source_format=source['format'],video_id=source['video']['video_id'],
        title=title or 'Generated Procedure Draft',summary='',target=None,review_status='draft',
        tools=tools,steps=[dict(step_number=s['step'],instruction=s['english'],instruction_ms=s['malay'],
            action=s['detected_action']['label'],tool=s['tool'],target=s['target'],start_time=s['start'],end_time=s['end'],
            precaution=s['precaution'],confidence_level=None,uncertainty=None,warnings=[]) for s in source['steps']],
        supporting=[],unresolved=[])
    from .draft_organization import details
    for original,step in zip(source['steps'],snapshot['steps']):
        if original.get('organization'):
            step['organization']=original['organization']
            step['warnings']=details(original['organization'])
    return source,snapshot


def export_root():
    base=get_settings().output_directory.resolve();root=base/'draft_template_exports'
    if filesystem_path(root).is_symlink() or filesystem_path(root).resolve().parent!=filesystem_path(base).resolve():
        raise DraftExportError('Unsafe company draft export directory')
    return root


@timed('document_export')
def export(draft, template_id, filename=None, cancel_event=None):
    source,snapshot=snapshot_draft(draft,filename)
    manifest,original,compatibility=template_export.compatible_template(template_id)
    cancel_event=cancel_event or Event()
    if cancel_event.is_set():raise DraftExportError('Company export cancelled',499)
    root=export_root();filesystem_path(root).mkdir(parents=True,exist_ok=True)
    export_id=str(uuid4());video_id=str(UUID(source['video']['video_id']))
    folder=contained(root,root/export_id)
    try:filesystem_path(folder).mkdir(exist_ok=False)
    except FileExistsError:raise DraftExportError('Company export identity already exists; no file overwritten',409) from None
    name=f'company_draft_{video_id}_{export_id}.docx'
    pending=contained(folder,folder/'.document.pending.docx');final=contained(folder,folder/name)
    pending_manifest=contained(folder,folder/'.manifest.pending');completed=contained(folder,folder/'manifest.json')
    cleanup=[pending,pending_manifest,folder/'procedure_snapshot.json',folder/'validation.json']
    try:
        _,snapshot_hash=template_export.render_snapshot(snapshot,manifest,original,compatibility,folder,pending.name)
        if cancel_event.is_set():raise DraftExportError('Company export cancelled before publication',499)
        record=DraftTemplateExportRecord(export_id=export_id,template_id=template_id,video_id=video_id,filename=name,
            download_url=f'/api/recognition/draft-template-exports/{export_id}/download/docx',step_count=len(snapshot['steps']),
            created_at=datetime.now(timezone.utc).isoformat(),template_sha256=manifest['sha256'],snapshot_sha256=snapshot_hash,
            generated_draft_sha256=hashlib.sha256(json.dumps(source,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest(),
            source_video_sha256=source['video']['source_sha256'],document_sha256=templates.sha(pending),
            document_bytes=filesystem_path(pending).stat().st_size)
        templates.save_new_json(pending_manifest,record.model_dump(mode='json'))
        if cancel_event.is_set():raise DraftExportError('Company export cancelled before publication',499)
        contained(root,folder);contained(folder,pending);contained(folder,final)
        publish_new(pending,final);cleanup.append(final)
        if templates.sha(final)!=record.document_sha256:
            raise DraftExportError('Company document failed integrity verification',409)
        publish_new(pending_manifest,completed)  # Publish completion marker LAST.
        return record.model_dump(mode='json',include=set(DraftTemplateExportRead.model_fields))
    except Exception as error:
        LOG.exception('Company draft export failed export_id=%s',export_id)
        if not filesystem_path(folder).is_symlink() and filesystem_path(folder).resolve().parent==filesystem_path(root).resolve():
            for path in cleanup:
                try:contained(folder,path);filesystem_path(path).unlink(missing_ok=True)
                except (OSError,DraftExportError):pass
            try:filesystem_path(folder).rmdir()
            except OSError:pass
        if isinstance(error,(DraftExportError,HTTPException)):raise
        raise DraftExportError('Company document generation failed; no incomplete document was published') from error


def completed_document(export_id):
    export_id=str(UUID(str(export_id)));root=export_root();folder=contained(root,root/export_id)
    marker=contained(folder,folder/'manifest.json')
    if not filesystem_path(marker).is_file():raise DraftExportError('Completed company document not found',404)
    try:record=DraftTemplateExportRecord.model_validate_json(filesystem_path(marker).read_text(encoding='utf-8'))
    except (ValueError,OSError):raise DraftExportError('Company export manifest failed integrity validation',409) from None
    expected=f'company_draft_{record.video_id}_{export_id}.docx'
    if str(record.export_id)!=export_id or record.filename!=expected or record.download_url!=f'/api/recognition/draft-template-exports/{export_id}/download/docx':
        raise DraftExportError('Company export identity mismatch',409)
    output=contained(folder,folder/record.filename);snapshot=contained(folder,folder/'procedure_snapshot.json')
    if not filesystem_path(output).is_file() or not filesystem_path(snapshot).is_file():
        raise DraftExportError('Completed company export content is missing',404)
    if (filesystem_path(output).stat().st_size!=record.document_bytes or templates.sha(output)!=record.document_sha256
            or templates.sha(snapshot)!=record.snapshot_sha256):
        raise DraftExportError('Company export failed its integrity check',409)
    return filesystem_path(output),record.filename
