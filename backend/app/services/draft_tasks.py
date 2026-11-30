"""Bounded, durable draft requests; never a database ProcessingJob or auto-retry."""
import asyncio
from copy import deepcopy
from datetime import datetime, timezone
import json
import hashlib
import math
import os
from pathlib import Path
from time import monotonic
from uuid import UUID, uuid4
from fastapi import HTTPException
from .processing_timing import timed


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + str(uuid4()) + '.tmp')
    try:
        with temporary.open('x', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def generation_identity():
    """Small inference dependency identity, never a historical project scan."""
    services=Path(__file__).resolve().parent;project=services.parents[2]
    paths=[services/name for name in ('draft_tasks.py','draft_language.py','draft_preparation.py',
           'draft_procedure.py','draft_terminology.py','video_scan.py','video_events.py',
           'video_clip_engine.py','video_clip_features.py','recognition_runtime.py','recognition_worker.py',
           'pipeline/qwen_only_config.py','draft_organization.py')]
    paths += [services.parent/'schemas/draft_procedure.py',
              project/'procedural_models_core_v3/BEST_HEAD_INFERENCE_V1_LOCK.json',
              project/'procedural_models_core_v3/FROZEN_HEADS_CLASS_MAP.json',
              project/'procedural_models_core_v3/best_head_inference.py']
    digest=hashlib.sha256(b'CORE_DRAFT_TASK_GENERATION_V1')
    for path in paths:
        digest.update(str(path.relative_to(project)).encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    digest.update(json.dumps({k:os.environ.get(k,default) for k,default in
        (('FYP_QWEN_ONLY_NUM_CTX','16384'),('FYP_QWEN_ONLY_NUM_PREDICT','4096'),
         ('ACTIONIX_DRAFT_ORGANIZATION','0'))},sort_keys=True).encode())
    return digest.hexdigest()


class DraftTasks:
    def __init__(self, root=None, timeout_seconds=None):
        self.root = Path(root) if root is not None else None
        self.timeout = float(timeout_seconds if timeout_seconds is not None else
                             os.environ.get('CORE_DRAFT_JOB_TIMEOUT_SECONDS', '7200'))
        if not math.isfinite(self.timeout) or not 0 < self.timeout <= 86400:
            raise ValueError('Draft task deadline must be finite, positive and <=86400 seconds')
        self.jobs = {}; self.tasks = {}; self.locks = {}
        self.active = None; self.closing = False

    def directory(self):
        if self.root is None:
            from ..config import get_settings
            self.root = get_settings().output_directory / 'draft_requests'
        return self.root

    def path(self, request_id):
        return self.directory() / str(UUID(str(request_id)))

    async def save(self, job):
        rid = job['request_id']
        async with self.locks.setdefault(rid, asyncio.Lock()):
            await asyncio.to_thread(atomic_json, self.path(rid) / 'status.json', deepcopy(job))

    async def load(self, request_id):
        rid = str(UUID(str(request_id)))
        if rid not in self.jobs:
            try:
                job = json.loads(await asyncio.to_thread((self.path(rid) / 'status.json').read_text, encoding='utf-8'))
            except FileNotFoundError:
                raise HTTPException(404, 'Draft request not found') from None
            if job['state'] == 'processing':
                if (self.path(rid)/'result.json').is_file():
                    job.update(state='completed',accepted_procedure_existed=True)
                else:
                    job.update(state='failed', finished_at=now(), error_status=503,
                               error='Backend restarted before this request completed; saved evidence retained; no automatic retry')
                self.jobs[rid] = job
                await self.save(job)
            self.jobs[rid] = job
        return self.jobs[rid]

    async def view(self, request_id, video_id, preview=None):
        job = await self.load(request_id)
        if job['video_id'] != str(video_id):
            raise HTTPException(404, 'Draft request not found for this video')
        if job['state'] == 'processing' and preview is not None:
            progress = preview.progress_status(job['request_id'], job['video_id'])
            if progress is not None:
                job['progress'] = progress
        result = {k: deepcopy(job[k]) for k in ('request_id','video_id','state','progress','started_at') if k in job}
        result['format'] = 'CORE_DRAFT_TASK_V1'
        if 'language_batches' in job:result['language_batches'] = deepcopy(job['language_batches'])
        if job['state'] == 'completed':
            result['result'] = json.loads(await asyncio.to_thread((self.path(job['request_id']) / 'result.json').read_text, encoding='utf-8'))
        elif job['state'] == 'failed':
            result.update(error_status=job['error_status'],error_message=
                          job['error'] if job['error_status']<500 else
                          'Draft processing timed out; saved evidence retained; no automatic retry' if job['error_status']==504 else
                          'Draft processing failed; saved diagnostics retained; no automatic retry')
        return result

    async def start(self, source, request_id, operation):
        from .recognition_runtime import file_sha
        rid, vid = str(UUID(str(request_id))), str(UUID(str(source['video_id'])))
        if self.closing:raise HTTPException(503, 'Draft service is shutting down')
        source_sha = await asyncio.to_thread(file_sha, Path(source['path']))
        generation=await asyncio.to_thread(generation_identity)
        signature = dict(video_id=vid, source_sha256=source_sha, stride_seconds=source['stride_seconds'],generation_identity=generation)
        try:
            existing = await self.load(rid)
        except HTTPException as error:
            if error.status_code != 404:raise
        else:
            if any(existing.get(k) != v for k,v in signature.items()):
                raise HTTPException(409, 'Draft request ID belongs to different source/settings')
            return existing
        # Recover a still-running or completed same-source request rather than
        # starting duplicate work after an HTTP disconnect/reload.
        index = self.directory() / 'latest' / (vid + '.json')
        try:
            latest = json.loads(await asyncio.to_thread(index.read_text, encoding='utf-8'))
            existing = await self.load(latest['request_id'])
            if existing['state'] in ('processing','completed') and all(existing.get(k) == v for k,v in signature.items()):
                return existing
        except FileNotFoundError:
            pass
        if self.active is not None:raise HTTPException(409, 'Another draft request is processing; no work was queued')
        self.active = rid  # admission is synchronous before the next await
        job = dict(request_id=rid, **signature, state='processing', started_at=now(),accepted_procedure_existed=False,
                   progress=dict(request_id=rid,video_id=vid,state='processing',phase='preparing',
                                 progress_percent=0,completed_units=0,total_units=None,
                                 progress_basis='completed_work_units_not_elapsed_time'))
        self.jobs[rid] = job
        try:
            await self.save(job)
            await asyncio.to_thread(atomic_json,index,dict(request_id=rid))
        except BaseException:
            self.active=None
            raise
        self.tasks[rid] = asyncio.create_task(self.run(job,operation))
        return job

    @timed('draft_task')
    async def run(self, job, operation):
        rid = job['request_id']; began = monotonic()
        async def artifact(name, value):
            if name not in ('recognition_timeline','language_rows','accepted_draft'):
                raise ValueError('Unexpected draft artifact')
            if name=='accepted_draft':job['accepted_procedure_existed']=True
            await asyncio.to_thread(atomic_json,self.path(rid)/(name+'.json'),value)
        async def language_progress(value):
            value=dict(value)
            batch=value.pop('batch_result',None)
            if batch is not None:
                index=value['completed_batches']
                if type(index) is not int or not 1<=index<=10000:raise ValueError('Invalid batch ordinal')
                await asyncio.to_thread(atomic_json,self.path(rid)/f'language_batch_{index:05d}.json',batch)
            job['language_batches'] = value
            await self.save(job)
        try:
            async with asyncio.timeout(self.timeout):
                result = await operation(artifact,language_progress)
            await asyncio.to_thread(atomic_json,self.path(rid)/'result.json',result)
            job.update(state='completed',accepted_procedure_existed=True,finished_at=now(),elapsed_seconds=monotonic()-began)
        except asyncio.CancelledError:
            job.update(state='failed',error_status=503,error='Draft cancelled for backend shutdown; evidence retained; no automatic retry',
                       finished_at=now(),failed_elapsed_seconds=monotonic()-began)
        except Exception as error:
            status = getattr(error,'status_code',504 if isinstance(error,TimeoutError) else 500)
            detail = getattr(error,'detail',str(error))
            job.update(state='failed',error_status=status,
                       error='Draft task exceeded its bounded total deadline; evidence retained; no automatic retry' if isinstance(error,TimeoutError) else str(detail)[:1000],
                       finished_at=now(),failed_elapsed_seconds=monotonic()-began)
        finally:
            try:await self.save(job)
            finally:
                if self.active==rid:self.active=None
                self.tasks.pop(rid,None)

    def begin_shutdown(self):
        self.closing=True
        for task in list(self.tasks.values()):task.cancel()

    async def close(self):
        self.begin_shutdown()
        if self.tasks:await asyncio.wait(list(self.tasks.values()),timeout=7.)


_service = DraftTasks()


def get_draft_tasks():
    return _service
