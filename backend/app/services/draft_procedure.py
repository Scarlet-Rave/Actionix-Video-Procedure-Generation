"""Preview coordinator; reuses Phase 3B/3C and never commits procedure records."""
import asyncio
from .draft_language import DraftLanguageError
from .draft_preparation import prepare_timeline,validate_language,assemble_draft,trusted_template_fallback
from .draft_terminology import LanguageValidationError
from .processing_timing import timed, attempt


class DraftPreviewService:
    def __init__(self):
        self.busy=False
        self.closing=False
        self.task=None
        self.progress=None

    @timed('draft_generation')
    async def generate(self,source,recognition,language_client,request_id=None,audit=None):
        from ..routers.recognition_events import scan_and_consolidate
        if self.closing:
            raise DraftLanguageError('Draft preview is shutting down',503)
        if self.busy:
            raise DraftLanguageError('Another draft preview is in progress; no request was queued',409)
        from .draft_organization import enabled
        organization_options = dict(organization_enabled=True) if enabled() else {}
        if request_id is not None and self.progress is not None and self.progress.request_id==str(request_id):
            raise DraftLanguageError('Draft request identity was already used; no request was replayed',409)
        from .draft_progress import DraftProgress,ProgressRecognition
        progress=DraftProgress(request_id,source['video_id'],recognition) if request_id is not None else None
        if progress is not None:self.progress=progress
        self.busy=True
        self.task=asyncio.current_task()
        try:
            timeline=await scan_and_consolidate(source,ProgressRecognition(recognition,progress) if progress else recognition)
            if audit is not None:await audit('recognition_timeline',timeline)
            try: rows=await asyncio.to_thread(prepare_timeline,timeline)
            except ValueError as error:
                raise DraftLanguageError('Invalid recognition timeline for draft preparation: '+str(error)[:200]) from error
            if audit is not None:await audit('language_rows',rows)
            if progress:
                progress.scan_finished(timeline)
                progress.advance(1,'language')
            with attempt('bilingual_generation'):
                try:
                    response,generation=await language_client.format(rows)
                except DraftLanguageError as error:
                    if not error.fallback_allowed: raise
                    try: response=await asyncio.to_thread(trusted_template_fallback,rows)
                    except ValueError as fallback_error:
                        raise DraftLanguageError(str(error)+'; no supported deterministic bilingual fallback covers these detected actions: '+str(fallback_error)[:250],
                                                 error.status,request_count=error.request_count) from fallback_error
                    generation=dict(mode='deterministic_glossary_fallback',model=None,model_digest=None,
                                    request_count=error.request_count,fallback_reason=str(error))
                if progress:progress.advance(2,'preview')
                try:
                    result=await asyncio.to_thread(assemble_draft,timeline,rows,response,generation,**organization_options)
                except LanguageValidationError as error:
                    try:
                        fallback=await asyncio.to_thread(trusted_template_fallback,rows)
                        fallback_generation=dict(mode='deterministic_glossary_fallback',model=None,model_digest=None,
                            request_count=generation['request_count'],fallback_reason='Rejected model wording: '+str(error)[:250])
                        result=await asyncio.to_thread(assemble_draft,timeline,rows,fallback,fallback_generation,**organization_options)
                    except ValueError as fallback_error:
                        raise DraftLanguageError('Draft rejected: '+str(error)[:250]+
                            '; no supported deterministic bilingual fallback covers every event: '+str(fallback_error)[:250],502) from error
                except ValueError as error:
                    # Invalid model content is rejected, never repaired or replaced.
                    raise DraftLanguageError('Draft rejected: '+str(error)[:250],502) from error
            if progress:progress.finish(success=True)
            return result
        except asyncio.CancelledError:
            if progress:progress.finish(cancelled=True)
            if self.closing:
                raise DraftLanguageError('Draft preview cancelled for backend shutdown',503) from None
            raise
        except Exception:
            if progress:progress.finish()
            raise
        finally:
            self.busy=False
            self.task=None

    def progress_status(self,request_id,video_id):
        progress=self.progress
        if progress is None or (progress.request_id,progress.video_id)!=(str(request_id),str(video_id)):
            return None
        return progress.snapshot()

    def begin_shutdown(self):
        self.closing=True
        if self.task is not None and not self.task.done(): self.task.cancel()

    async def close(self):
        self.begin_shutdown()
        if self.task is not None and self.task is not asyncio.current_task():
            await asyncio.wait({self.task},timeout=7.)


_SERVICE=DraftPreviewService()


def get_draft_preview_service():
    return _SERVICE

