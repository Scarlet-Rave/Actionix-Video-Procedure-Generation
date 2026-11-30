"""Append-only per-attempt audit events; no schema change or historical backfill."""
import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps
import inspect
import json
import logging
import os
from pathlib import Path
from time import monotonic
from uuid import uuid4

LOG = logging.getLogger(__name__)
CURRENT = ContextVar('actionix_processing_attempt', default=None)


def directory():
    from ..config import get_settings
    return Path(os.environ.get('ACTIONIX_TIMING_DIRECTORY') or
                get_settings().output_directory / 'evaluation_timings')


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def write_event(path, value, mode):
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open(mode, encoding='utf-8') as stream:
            stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        return True
    except OSError:
        # Observability must not replace processing results/errors or trigger retries.
        LOG.exception('Could not persist processing timing event: %s', path)
        return False


@contextmanager
def attempt(operation, **metadata):
    parent = CURRENT.get()
    record = {k: parent.get(k) if parent else None for k in ('video_id', 'job_id', 'request_id')}
    record.update({k: str(v) for k, v in metadata.items() if v is not None})
    identity = str(uuid4())
    record.update(format='ACTIONIX_PROCESSING_TIMING_V1', attempt_id=identity,
                  root_attempt_id=parent['root_attempt_id'] if parent else identity,
                  parent_attempt_id=parent['attempt_id'] if parent else None,
                  operation=operation, started_at=utcnow(), finished_at=None,
                  elapsed_seconds=None, status='processing', clock='monotonic', pid=os.getpid())
    path = directory() / (identity + '.jsonl')
    began = monotonic()
    persisted = write_event(path, dict(record, event='started'), 'x')
    token = CURRENT.set(record)
    try:
        yield record
    except BaseException as error:
        record['status'] = 'cancelled' if isinstance(error, asyncio.CancelledError) else 'failed'
        record['error_type'] = type(error).__name__
        record['error_status'] = getattr(error, 'status_code', getattr(error, 'status', None))
        raise
    finally:
        record.update(finished_at=utcnow(), elapsed_seconds=max(0., monotonic()-began))
        if record['status'] == 'processing':
            record['status'] = 'completed'
        try:
            if persisted:
                write_event(path, dict(record, event='finished'), 'a')
        finally:
            CURRENT.reset(token)


def metadata(arguments):
    result = {}
    for key in ('source', 'job'):
        item = arguments.get(key)
        if isinstance(item, dict):
            result.update({k: item[k] for k in ('video_id', 'request_id') if item.get(k) is not None})
    draft = arguments.get('draft')
    if isinstance(draft, dict) and isinstance(draft.get('video'), dict):
        result['video_id'] = draft['video'].get('video_id')
    procedure = arguments.get('procedure')
    if procedure is not None:
        result['video_id'] = getattr(procedure, 'video_id', None)
    for key in ('request_id', 'job_id'):
        if arguments.get(key) is not None:
            result[key] = arguments[key]
    return result


def timed(operation):
    """Keep callable signatures and propagate ownership into asyncio.to_thread."""
    def decorate(function):
        signature = inspect.signature(function)
        if inspect.iscoroutinefunction(function):
            @wraps(function)
            async def wrapped(*args, **kwargs):
                arguments = signature.bind(*args, **kwargs).arguments
                with attempt(operation, **metadata(arguments)) as record:
                    result = await function(*args, **kwargs)
                    job = arguments.get('job')
                    if isinstance(job, dict) and job.get('state') == 'failed':
                        record.update(status='failed', error_status=job.get('error_status'))
                    return result
        else:
            @wraps(function)
            def wrapped(*args, **kwargs):
                with attempt(operation, **metadata(signature.bind(*args, **kwargs).arguments)):
                    return function(*args, **kwargs)
        return wrapped
    return decorate


def read_attempts(root=None):
    """A start-only record stays incomplete: no fabricated crash time/elapsed."""
    records = []
    for path in sorted(Path(root or directory()).glob('*.jsonl')):
        events = []
        for line in path.read_text(encoding='utf-8').splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                LOG.warning('Incomplete/corrupt timing line retained: %s', path)
        if not events:
            continue
        record = dict(events[-1])
        if record.get('event') != 'finished':
            record.update(status='incomplete', finished_at=None, elapsed_seconds=None)
        record.pop('event', None)
        records.append(record)
    return sorted(records, key=lambda r: (r['started_at'], r['attempt_id']))


class RecognitionTimingMiddleware:
    """Log standalone pinned scan/clip routes without editing their frozen files."""
    PATHS = {'/api/recognition/scan-video', '/api/recognition/infer-video-clip'}

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http' or scope.get('method') != 'POST' or scope['path'] not in self.PATHS:
            return await self.app(scope, receive, send)
        messages = []; body = bytearray()
        while True:
            message = await receive(); messages.append(message)
            if message['type'] != 'http.request':
                break
            if len(body) < 65536:
                body.extend(message.get('body', b'')[:65536-len(body)])
            if not message.get('more_body', False):
                break
        try:
            video_id = json.loads(body).get('video_id')
        except (ValueError, AttributeError):
            video_id = None
        async def replay():
            return messages.pop(0) if messages else await receive()
        with attempt('recognition', video_id=video_id, route=scope['path']) as record:
            async def observed_send(message):
                if message['type'] == 'http.response.start':
                    record['http_status'] = message['status']
                    if message['status'] >= 400:
                        record['status'] = 'failed'
                await send(message)
            await self.app(scope, replay, observed_send)
