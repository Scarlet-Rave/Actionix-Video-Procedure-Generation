"""Faithful draft projection + existing renderers; atomic files, no SQL or inference."""
from datetime import datetime,timezone
from decimal import Decimal,ROUND_HALF_UP
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
from threading import Event
from uuid import UUID,uuid4
from .processing_timing import timed
from ..config import get_settings
from ..schemas.draft_procedure import DraftProcedure
from ..schemas.draft_export import DraftExportRead,DraftExportRecord

WARNING='AI-generated draft — human review required'
TITLE='Automated Procedure Draft'
MEDIA={'docx':'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
       'pdf':'application/pdf'}
LOG=logging.getLogger(__name__)


class DraftExportError(RuntimeError):
    def __init__(self,message,status=500):
        super().__init__(message);self.status=status


def filesystem_path(path):
    """Extended absolute Windows path for I/O; never a client path or filename.

    The stored filename plus OneDrive project root exceeds legacy MAX_PATH.
    Keep the logical Path for metadata and use this only at filesystem edges.
    """
    path=Path(path)
    if os.name!='nt':return path
    value=os.path.abspath(os.fspath(path))
    if value.startswith('\\\\?\\'):return Path(value)
    if value.startswith('\\\\'):return Path('\\\\?\\UNC\\'+value[2:])
    return Path('\\\\?\\'+value)


def timestamp(seconds):
    if isinstance(seconds,bool) or not isinstance(seconds,(int,float)) or not math.isfinite(seconds) or seconds<0:
        raise ValueError('Invalid source timestamp')
    tenths=int((Decimal(str(seconds))*10).quantize(Decimal('1'),rounding=ROUND_HALF_UP))
    minutes,remainder=divmod(tenths,600)
    whole,fraction=divmod(remainder,10)
    return f'{minutes:02d}:{whole:02d}.{fraction}'


def document_blocks(draft):
    """Whitelisted visible fields only; source values/wording are never rewritten."""
    source=DraftProcedure.model_validate(draft).model_dump(mode='json')
    blocks=[('title',TITLE),('body',WARNING),('detail','Video ID: '+source['video']['video_id']),
        ('detail','Duration: '+timestamp(source['video']['duration_seconds'])),
        ('detail','Review Status: Draft'),('detail','Source: CORE_DRAFT_PROCEDURE_V1'),
        ('body','Human review required: Yes'),('h1','Procedure Steps')]
    for step in source['steps']:
        if step.get('organization'):
            from .draft_organization import details
            blocks.extend(('body', text) for text in details(step['organization']))
            blocks.append(('detail','Recognized action: '+step['detected_action']['label']))
            blocks.append(('detail','Source event: '+str(step['event_index'])))
        heading=('Source event ' if step.get('organization') else 'Step ')+str(step['step'])
        blocks.extend([('h2',heading),
            ('detail','English: '+step['english']),('detail','Bahasa Melayu: '+step['malay']),
            ('detail','Timestamp: '+timestamp(step['start'])+' – '+timestamp(step['end'])),
            ('detail','Tool: '+(step['tool'] if step['tool'] is not None else 'None')),
            ('detail','Target: '+step['target']),
            ('detail','Precaution: '+(step['precaution'] if step['precaution'] is not None else 'None')),
            # A body paragraph ends the detail keep-with-next chain at each step.
            ('body','Support level: '+('Multiple windows' if step['support_level']=='multi_window' else 'Single window'))])
    return source,blocks


def existing_renderer():
    from .pipeline.common import research
    return research('generate_procedure_documents')


def render_docx(renderer,blocks,path):
    path=filesystem_path(path)
    renderer.word_document(blocks,path)
    from docx import Document
    document=Document(path)
    # The shared renderer already keeps step paragraphs with the next one.
    # Word additionally needs keep-lines-together so long bilingual paragraphs
    # do not split away from the same step's tool/timestamp metadata.
    for paragraph in document.paragraphs:
        paragraph.paragraph_format.keep_together=True
    document.save(path)


def validate_document(path,kind,blocks):
    path=filesystem_path(path)
    if not path.is_file() or path.is_symlink() or path.stat().st_size==0:
        raise DraftExportError('Document renderer produced no valid file')
    if kind=='docx':
        from docx import Document
        text='\n'.join(p.text for p in Document(path).paragraphs)
    else:
        from pypdf import PdfReader
        reader=PdfReader(path)
        if not reader.pages:raise DraftExportError('PDF contains no pages')
        # The existing ReportLab renderer paints its footer before the body.
        # Remove only that known page-prefix furniture so a body paragraph
        # split across pages remains contiguous during content verification.
        footer=existing_renderer().NOTE
        pages=[]
        for number,page in enumerate(reader.pages,start=1):
            extracted=page.extract_text() or ''
            prefix=r'^'+re.escape(footer)+r'\s*Page\s+'+str(number)+r'\s*'
            pages.append(re.sub(prefix,'',extracted,count=1))
        text='\n'.join(pages)
    normalize=lambda value:re.sub(r'\s+',' ',value).strip()
    text=normalize(text);position=0
    for _,content in blocks:
        expected=normalize(content)
        found=text.find(expected,position)
        if found<0:
            raise DraftExportError('Generated document did not preserve all draft content in order')
        position=found+len(expected)


def _hash(path):
    digest=hashlib.sha256()
    with filesystem_path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def export_root():
    base=get_settings().output_directory.resolve()
    root=base/'draft_exports'
    if filesystem_path(root).is_symlink() or filesystem_path(root).resolve().parent!=filesystem_path(base).resolve():
        raise DraftExportError('Unsafe configured draft export directory')
    return root


def contained(root,path):
    native_root,native_path=filesystem_path(root),filesystem_path(path)
    if native_root.is_symlink() or native_path.is_symlink() or native_path.resolve().parent!=native_root.resolve():
        raise DraftExportError('Unsafe draft export path')
    return path


def publish_new(temporary,final):
    """Atomic publication without replacement, on Windows and test platforms."""
    if os.name=='nt':
        # Extended paths bypass MAX_PATH without changing registry settings.
        # Windows rename still fails if final already exists.
        os.rename(filesystem_path(temporary),filesystem_path(final))
    else:
        os.link(temporary,final)    # Atomic create-if-absent; no overwrite.
        temporary.unlink()


class DraftDocumentExporter:
    def __init__(self,renderer_factory=None):
        self.renderer_factory=renderer_factory or existing_renderer

    @timed('document_export')
    def export(self,draft,kind,cancel_event=None):
        if kind not in MEDIA:raise DraftExportError('Unsupported draft document format',422)
        source,blocks=document_blocks(draft)
        cancel_event=cancel_event or Event()
        if cancel_event.is_set():raise DraftExportError('Draft export cancelled',499)
        root=export_root();filesystem_path(root).mkdir(parents=True,exist_ok=True)
        export_id=str(uuid4());video_id=str(UUID(source['video']['video_id']))
        folder=contained(root,root/export_id)
        try:filesystem_path(folder).mkdir(exist_ok=False)
        except FileExistsError:raise DraftExportError('Draft export identity already exists; no file overwritten',409) from None
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        filename=f'draft_procedure_{video_id}_{stamp}_{export_id}.{kind}'
        final=contained(folder,folder/filename)
        pending=contained(folder,folder/('.pending.'+kind))
        pending_manifest=contained(folder,folder/'.manifest.pending')
        manifest=contained(folder,folder/'manifest.json')
        published=False
        stage='renderer_loading'
        try:
            renderer=self.renderer_factory()
            stage=kind+'_render'
            if kind=='docx':render_docx(renderer,blocks,pending)
            else:renderer.pdf_document(blocks,filesystem_path(pending))
            stage='document_validation'
            validate_document(pending,kind,blocks)
            if cancel_event.is_set():raise DraftExportError('Draft export cancelled before publication',499)
            contained(root,folder);contained(folder,pending);contained(folder,final)
            if filesystem_path(final).exists():raise DraftExportError('Draft document already exists; no file overwritten',409)
            stage='manifest_preparation'
            record=DraftExportRecord(export_id=export_id,document_format=kind,filename=filename,
                download_url=f'/api/recognition/draft-exports/{export_id}/download/{kind}',
                video_id=video_id,step_count=len(source['steps']),
                created_at=datetime.now(timezone.utc).isoformat(),document_sha256=_hash(pending),
                draft_sha256=hashlib.sha256(json.dumps(source,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest(),
                document_bytes=filesystem_path(pending).stat().st_size)
            with filesystem_path(pending_manifest).open('x',encoding='utf-8') as stream:
                json.dump(record.model_dump(mode='json'),stream,ensure_ascii=False,allow_nan=False)
                stream.flush();os.fsync(stream.fileno())
            if cancel_event.is_set():raise DraftExportError('Draft export cancelled before publication',499)
            stage='document_publication'
            publish_new(pending,final)
            published=True
            stage='published_document_verification'
            if filesystem_path(final).stat().st_size!=record.document_bytes or _hash(final)!=record.document_sha256:
                raise DraftExportError('Published draft document failed integrity verification')
            stage='manifest_publication'
            publish_new(pending_manifest,manifest)  # Completion marker is always last.
            return record.model_dump(mode='json',include=set(DraftExportRead.model_fields))
        except Exception as error:
            LOG.exception('Draft %s export failed stage=%s export_id=%s',kind.upper(),stage,export_id)
            # Only known files in THIS exclusive directory are removed. No
            # recursive cleanup, historical outputs or arbitrary computed paths.
            if not filesystem_path(folder).is_symlink() and filesystem_path(folder).resolve().parent==filesystem_path(root).resolve():
                for path in (pending,pending_manifest,final if published else pending,manifest):
                    try:
                        contained(folder,path)
                        filesystem_path(path).unlink(missing_ok=True)
                    except (OSError,DraftExportError):pass
                try:filesystem_path(folder).rmdir()
                except OSError:pass
            if isinstance(error,DraftExportError):raise
            raise DraftExportError('Draft document export failed; no incomplete document was published') from error


def completed_document(export_id,kind):
    if kind not in MEDIA:raise DraftExportError('Unsupported document format',422)
    export_id=str(UUID(str(export_id)))
    root=export_root();folder=contained(root,root/export_id)
    manifest=contained(folder,folder/'manifest.json')
    if not filesystem_path(manifest).is_file():raise DraftExportError('Completed draft export not found',404)
    try:
        record=DraftExportRecord.model_validate_json(filesystem_path(manifest).read_text(encoding='utf-8'))
    except (ValueError,OSError):raise DraftExportError('Draft export manifest is invalid',409) from None
    if str(record.export_id)!=export_id or record.document_format!=kind:
        raise DraftExportError('Completed draft export not found',404)
    if not record.filename.startswith('draft_procedure_'+str(record.video_id)+'_') or not record.filename.endswith('_'+export_id+'.'+kind):
        raise DraftExportError('Draft export filename binding is invalid',409)
    path=contained(folder,folder/record.filename)
    if not filesystem_path(path).is_file():raise DraftExportError('Generated draft document is missing',404)
    if filesystem_path(path).stat().st_size!=record.document_bytes or _hash(path)!=record.document_sha256:
        raise DraftExportError('Generated draft document failed integrity verification',409)
    return filesystem_path(path),record.filename

