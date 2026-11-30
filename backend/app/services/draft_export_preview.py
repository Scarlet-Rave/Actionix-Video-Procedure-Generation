"""One draft per export request; off-loop rendering, cancellation and no SQL writes."""
import asyncio
from threading import Event
from .draft_export import DraftDocumentExporter,DraftExportError
from .processing_timing import timed


class DraftExportPreview:
    def __init__(self,exporter=None):
        self.exporter=exporter or DraftDocumentExporter()
        self.busy=False;self.closing=False;self.task=None

    @timed('draft_export_request')
    async def export_saved(self,source,kind,save_receipt,expected_draft_sha256,request_id=None):
        """Render a verified server receipt without recognition or language generation."""
        import hashlib
        import json
        from pathlib import Path
        from .generated_drafts import load_receipt, receipt_path
        from .recognition_runtime import file_sha
        if self.closing:raise DraftExportError('Draft exports are shutting down',503)
        if self.busy:raise DraftExportError('Another draft export is in progress; no request was queued',409)
        if kind not in ('docx','pdf'):raise DraftExportError('Unsupported draft export format',422)
        self.busy=True;self.task=asyncio.current_task();cancel_event=Event()
        try:
            try:receipt=await asyncio.to_thread(load_receipt,receipt_path(save_receipt))
            except FileNotFoundError:raise DraftExportError('Generated draft receipt not found',404) from None
            except (OSError,ValueError):raise DraftExportError('Generated draft receipt could not be verified',409) from None
            draft=receipt.model_dump(mode='json')
            digest=hashlib.sha256(json.dumps(draft,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
            if str(receipt.video.video_id)!=str(source['video_id']) or digest!=expected_draft_sha256:
                raise DraftExportError('Saved draft does not match the requested first-pass procedure',409)
            if receipt.video.source_sha256!=await asyncio.to_thread(file_sha,Path(source['path'])):
                raise DraftExportError('Uploaded source differs from the saved draft',409)
            return await asyncio.to_thread(self.exporter.export,draft,kind,cancel_event)
        except asyncio.CancelledError:
            cancel_event.set()
            if self.closing:raise DraftExportError('Draft export cancelled for backend shutdown',503) from None
            raise
        finally:self.busy=False;self.task=None

    @timed('draft_export_request')
    async def generate(self,source,kind,recognition,language,preview,request_id=None):
        from ..routers.recognition_draft import preview_operation
        if self.closing:raise DraftExportError('Draft exports are shutting down',503)
        if self.busy:raise DraftExportError('Another draft export is in progress; no request was queued',409)
        if kind not in ('docx','pdf'):raise DraftExportError('Unsupported draft export format',422)
        self.busy=True;self.task=asyncio.current_task()
        cancel_event=Event()
        try:
            if request_id is None:
                draft=await preview_operation(source,recognition,language,preview)
            else:
                draft=await preview_operation(source,recognition,language,preview,request_id)
            return await asyncio.to_thread(self.exporter.export,draft,kind,cancel_event)
        except asyncio.CancelledError:
            cancel_event.set()
            if self.closing:raise DraftExportError('Draft export cancelled for backend shutdown',503) from None
            raise
        finally:
            self.busy=False;self.task=None

    def begin_shutdown(self):
        self.closing=True
        if self.task is not None and not self.task.done():self.task.cancel()

    @timed('draft_template_export_request')
    async def generate_template(self,source,template_id,filename,recognition,language,preview,request_id=None):
        from ..routers.recognition_draft import preview_operation
        from . import template_export,draft_template_export
        if self.closing:raise DraftExportError('Draft exports are shutting down',503)
        if self.busy:raise DraftExportError('Another draft export is in progress; no request was queued',409)
        self.busy=True;self.task=asyncio.current_task();cancel_event=Event()
        try:
            # Reject a missing/corrupt/incompatible template before ANY generation.
            await asyncio.to_thread(template_export.compatible_template,template_id)
            if request_id is None:
                draft=await preview_operation(source,recognition,language,preview)
            else:
                draft=await preview_operation(source,recognition,language,preview,request_id)
            from ..schemas.draft_procedure import DraftProcedure
            if str(DraftProcedure.model_validate(draft).video.video_id)!=source['video_id']:
                raise DraftExportError('Generated draft does not match the uploaded video',409)
            return await asyncio.to_thread(draft_template_export.export,draft,template_id,filename,cancel_event)
        except asyncio.CancelledError:
            cancel_event.set()
            if self.closing:raise DraftExportError('Company export cancelled for backend shutdown',503) from None
            raise
        finally:self.busy=False;self.task=None

    async def close(self):
        self.begin_shutdown()
        if self.task is not None and self.task is not asyncio.current_task():
            await asyncio.wait({self.task},timeout=7.)


_SERVICE=DraftExportPreview()


def get_draft_export_preview():
    return _SERVICE

