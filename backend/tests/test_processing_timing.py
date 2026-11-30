"""Synthetic clocks, ASGI stubs and disposable files; no models/videos/DB writes."""
import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from unittest.mock import MagicMock
from types import SimpleNamespace
from app.services import processing_timing as timing
from app.export_processing_timings import select, summarize


class TimingTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.directory = patch.object(timing, 'directory', return_value=self.root)
        self.directory.start()

    async def asyncTearDown(self):
        self.directory.stop(); self.temp.cleanup()

    def test_monotonic_duration_ignores_backwards_wall_clock(self):
        with patch.object(timing, 'monotonic', side_effect=[10., 12.5]), \
             patch.object(timing, 'utcnow', side_effect=['2026-11-15T10:00:00+00:00','2026-11-15T09:00:00+00:00']):
            with timing.attempt('recognition', video_id='video'):
                pass
        record = timing.read_attempts()[0]
        self.assertEqual(record['elapsed_seconds'], 2.5)
        self.assertEqual(record['status'], 'completed')
        self.assertEqual(record['video_id'], 'video')
        self.assertIsNone(timing.CURRENT.get())

    async def test_nested_stage_ownership_survives_thread_and_failures_keep_partial_work(self):
        @timing.timed('document_export')
        def render():
            return 'unchanged-result'
        with self.assertRaises(ValueError):
            with timing.attempt('draft_task', video_id='video', request_id='request'):
                with timing.attempt('recognition'):
                    pass
                self.assertEqual(await asyncio.to_thread(render), 'unchanged-result')
                with timing.attempt('bilingual_generation'):
                    raise ValueError('fixture')
        records = timing.read_attempts()
        self.assertEqual(len(records), 4)
        self.assertEqual({r['video_id'] for r in records}, {'video'})
        self.assertEqual(len({r['root_attempt_id'] for r in records}), 1)
        summary = summarize(records)[0]
        self.assertEqual(summary['status'], 'failed')
        self.assertTrue(all(summary[s+'_seconds'] is not None for s in ('recognition','bilingual_generation','document_export')))

    def test_retry_does_not_overwrite_previous_attempt(self):
        for fail in [True, False]:
            try:
                with timing.attempt('pipeline_job', video_id='video', job_id='same-job'):
                    if fail:
                        raise RuntimeError('fixture')
            except RuntimeError:
                first = {p:p.read_bytes() for p in self.root.glob('*.jsonl')}
        records = timing.read_attempts()
        self.assertEqual(len(records), 2)
        self.assertEqual({r['status'] for r in records}, {'completed','failed'})
        self.assertEqual(len({r['attempt_id'] for r in records}), 2)
        for path,content in first.items():
            self.assertEqual(path.read_bytes(), content)

    async def test_cancellation_and_swallowed_task_failure_are_not_successes(self):
        began = asyncio.Event()
        @timing.timed('draft_generation')
        async def wait(source):
            began.set(); await asyncio.Event().wait()
        task = asyncio.create_task(wait({'video_id':'video'}))
        await began.wait(); task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        @timing.timed('draft_task')
        async def failed(job):
            job.update(state='failed', error_status=504)
        await failed({'video_id':'video','request_id':'request'})
        records = timing.read_attempts()
        self.assertEqual({r['status'] for r in records}, {'cancelled','failed'})
        self.assertTrue(all(r['finished_at'] and r['elapsed_seconds'] >= 0 for r in records))

    def test_partial_crash_record_retains_unknown_finish_and_elapsed(self):
        record = dict(attempt_id='partial',root_attempt_id='partial',parent_attempt_id=None,
                      started_at='known',status='processing',operation='recognition',video_id='video')
        path=self.root/'partial.jsonl';path.write_text(json.dumps(dict(record,event='started'))+'\n'+'{"unfinished')
        before=path.read_bytes();result=timing.read_attempts()[0]
        self.assertEqual(result['status'], 'incomplete')
        self.assertIsNone(result['finished_at']);self.assertIsNone(result['elapsed_seconds'])
        self.assertEqual(path.read_bytes(),before)
        self.assertIsNone(summarize([result])[0]['document_export_seconds'])

    async def test_standalone_route_body_status_and_video_identity_preserved(self):
        messages=[dict(type='http.request',body=b'{"video_',more_body=True),
                  dict(type='http.request',body=b'id":"video"}',more_body=False)]
        received=[];sent=[]
        async def receive():
            return messages.pop(0)
        async def send(message):
            sent.append(message)
        async def app(scope,receive,send):
            received.extend([await receive(),await receive()])
            await send(dict(type='http.response.start',status=503,headers=[]))
            await send(dict(type='http.response.body',body=b'unchanged'))
        original=list(messages)
        await timing.RecognitionTimingMiddleware(app)({'type':'http','method':'POST','path':'/api/recognition/scan-video'},receive,send)
        self.assertEqual(received,original)
        self.assertEqual(sent[-1]['body'],b'unchanged')
        record=timing.read_attempts()[0]
        self.assertEqual((record['video_id'],record['status'],record['http_status']),('video','failed',503))

    def test_export_selects_all_uploads_and_retries_for_manifest_filenames(self):
        records=[dict(video_id=v,attempt_id=str(i)) for i,v in enumerate(['a','b','a','c'])]
        videos=[dict(id='a',original_filename='one.mp4'),dict(id='b',original_filename='one.mp4'),dict(id='c',original_filename='other.mp4')]
        rows=select(records,videos,{'one.mp4'})
        self.assertEqual([r['video_id'] for r in rows],['a','b','a'])

    def test_logging_io_failure_does_not_replace_processing_exception(self):
        with patch.object(timing.Path,'open',side_effect=OSError('fixture')),self.assertLogs(timing.LOG,level='ERROR'):
            with self.assertRaisesRegex(ValueError,'original'):
                with timing.attempt('recognition',video_id='video'):
                    raise ValueError('original')

    def test_queue_worker_logs_caught_runner_failure_and_same_job_retry_separately(self):
        from app.services.pipeline.orchestrator import Worker
        job=SimpleNamespace(id='job',video_id='video',status='queued',started_at=None,
                            video=SimpleNamespace(status='queued'))
        session=MagicMock();session.scalars.return_value=[];session.scalar.return_value=job;session.get.return_value=job
        session_factory=MagicMock();session_factory.return_value.__enter__.return_value=session
        engine=MagicMock();engine.connect.return_value.__enter__.return_value.scalar.return_value=1
        runner=SimpleNamespace(engine=engine)
        for terminal in ['failed','completed']:
            runner.execute=lambda job_id:setattr(job,'status',terminal)
            with patch('app.services.pipeline.orchestrator.Session',session_factory):
                self.assertTrue(Worker(runner).run_one())
        records=timing.read_attempts()
        self.assertEqual(len(records),2)
        self.assertEqual({r['status'] for r in records},{'failed','completed'})
        self.assertEqual({r['video_id'] for r in records},{'video'})
        self.assertEqual({r['job_id'] for r in records},{'job'})


if __name__=='__main__':
    unittest.main()
