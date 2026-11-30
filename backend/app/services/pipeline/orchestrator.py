"""Durable MySQL queue, one local thread and a cross-process GPU advisory lock.

The lock is held on a dedicated MySQL connection throughout a job. Queued rows
survive application restarts. A crashed processing job is failed explicitly on
restart rather than pretending a partly written stage has completed.
"""
import logging
import threading
import time
import traceback
import shutil
from pathlib import Path
from sqlalchemy import select, text
from sqlalchemy.orm import Session
from ...config import get_settings
from ...database import get_engine
from ...models import Video, ProcessingJob, Procedure, Artifact
from ...models.common import utcnow
from ..procedure_service import import_procedure
from ..project_paths import resolve_project_path
from ..processing_timing import attempt
from .common import Context, Ollama, PipelineError, metadata, save, read, preflight_dependencies

log=logging.getLogger(__name__)
log.setLevel(logging.INFO)
if not log.handlers:
    handler=logging.StreamHandler()
    handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
    log.addHandler(handler)
log.propagate=False
LOCK='fyp_backend_gpu_pipeline_v1'
STAGES=(('object_discovery',10),('hand_object_detection',25),('hoi_evidence',45),
    ('motion_segmentation',60),('visual_interpretation',75),('procedure_reasoning',90),('document_generation',97))


def real_stages():
    from . import object_discovery, hand_object_detection, hoi_evidence, motion_segmentation
    from . import visual_interpretation, procedure_reasoning, document_generation
    return {m.__name__.split('.')[-1]:m.run for m in (object_discovery,hand_object_detection,
        hoi_evidence,motion_segmentation,visual_interpretation,procedure_reasoning,document_generation)}


class Runner:
    def __init__(self, engine=None, output=None, stages=None, client_factory=Ollama):
        self.engine=engine if engine is not None else get_engine()
        self.output=Path(output) if output is not None else get_settings().output_directory
        self.stages=stages if stages is not None else real_stages()
        self.client_factory=client_factory

    def restore_context(self, ctx, count, actual):
        """Restore only a validated completed prefix from this same job/video.

        HTTP retries never accept arbitrary paths, imported research results or
        replacement semantic content. Completed artifact files stay untouched.
        """
        root=ctx.workspace
        if count:
            prior=read(root/'discovery/video_metadata.json')
            if resolve_project_path(prior['video']).resolve()!=ctx.video.resolve() or any(prior[k]!=actual[k] for k in
                ('total_frames','fps','width','height','duration_seconds')):
                raise PipelineError('Cached evidence does not match the uploaded video.')
            discovery=read(root/'discovery/object_discovery.json')
            from .object_discovery import select_target
            ctx.data.update(metadata=prior,discovery=discovery,target=select_target(discovery))
        if count>=2:
            hand=read(root/'hand_object_detection/object_hand_detection.json')
            semantic=hand['semantic_tool_candidate']; local=hand['localization_tool_candidate']
            ctx.data.update(semantic_tool=semantic,localization_tool=local,
                tool_candidates=list(dict.fromkeys(p for p in (semantic,local) if p)))
        if count>=3: ctx.data['hoi']=read(root/'hoi_evidence/full_video_generic_hoi_evidence.json')
        if count>=4: ctx.data['motion']=read(root/'motion_segmentation/motion_segments.json')
        if count>=5: ctx.data['semantic']=read(root/'semantic_interpretation/semantic_interpretation.json')
        if count>=6:
            ctx.data['procedure_path']=root/'procedure/procedure.json'
            ctx.data['procedure']=read(ctx.data['procedure_path'])
            with Session(self.engine) as session:
                matches=session.scalars(select(Procedure).where(Procedure.video_id==session.get(ProcessingJob,ctx.workspace.name).video_id)).all()
                ctx.data['procedure_id']=next((p.id for p in matches if p.source_json_path and resolve_project_path(p.source_json_path).resolve()==ctx.data['procedure_path'].resolve()),None)
            if not ctx.data['procedure_id']: raise PipelineError('Validated procedure persistence is missing.')
        if count==2:
            ctx.client.release()
            from .detector import Detector
            ctx.detector=Detector()

    def record_outputs(self, session, job, outputs):
        for kind,path in outputs:
            path=Path(path).resolve()
            workspace=(self.output/job.id).resolve()
            if not path.is_relative_to(workspace) or not path.is_file() or not path.stat().st_size:
                raise PipelineError('Pipeline artifact is missing or outside its job workspace.')
            existing=session.scalar(select(Artifact).where(Artifact.video_id==job.video_id,
                Artifact.file_path==str(path),Artifact.artifact_type==kind))
            if existing:
                existing.processing_job_id=job.id
            else:
                session.add(Artifact(video_id=job.video_id,processing_job_id=job.id,artifact_type=kind,file_path=str(path)))

    def execute(self, job_id):
        workspace=self.output/job_id; workspace.mkdir(parents=True,exist_ok=True)
        timeline=[]; started=time.perf_counter(); ctx=None; wall_started=utcnow()
        try:
            previous=read(workspace/'execution.json') if (workspace/'execution.json').is_file() else None
            if previous:
                timeline=previous['stages']
                if previous['status']!='failed' or [t['stage'] for t in timeline]!=[s[0] for s in STAGES[:len(timeline)]]:
                    raise PipelineError('Cached stage history cannot be safely resumed.')
                # Copy failed attempt files before reusing the failed-stage folder.
                # Both resolved archive/source paths are confined to this job.
                archive=workspace/'attempts'/str(len(list((workspace/'attempts').glob('*')))+1)
                archive.mkdir(parents=True,exist_ok=True)
                for filename in ('execution.json','failure.log'):
                    if (workspace/filename).is_file(): shutil.copy2(workspace/filename,archive/filename)
                stage=STAGES[len(timeline)][0]
                directory={'object_discovery':'discovery','visual_interpretation':'semantic_interpretation',
                    'procedure_reasoning':'procedure','document_generation':'documents'}.get(stage,stage)
                source=workspace/directory; destination=archive/directory
                if not source.resolve().is_relative_to(workspace.resolve()) or not destination.resolve().is_relative_to(workspace.resolve()):
                    raise PipelineError('Attempt archive is outside its workspace.')
                if source.exists(): shutil.copytree(source,destination)
            with Session(self.engine) as session:
                job=session.get(ProcessingJob,job_id)
                video_path=resolve_project_path(job.video.file_path)
                job.status=job.video.status='processing'
                if job.started_at is None: job.started_at=utcnow()
                wall_started=job.started_at
                job.current_stage=STAGES[len(timeline)][0]; session.commit()
            ctx=Context(video_path,workspace,self.client_factory())
            ctx.client.preflight()
            preflight_dependencies()
            actual=metadata(video_path)
            ctx.data['metadata']=actual
            if previous: self.restore_context(ctx,len(timeline),actual)
            with Session(self.engine) as session:
                video=session.get(ProcessingJob,job_id).video
                for key in ('fps','total_frames','width','height','duration_seconds'): setattr(video,key,actual[key])
                session.commit()
            for name,progress in STAGES[len(timeline):]:
                with Session(self.engine) as session:
                    job=session.get(ProcessingJob,job_id); job.current_stage=name; session.commit()
                log.info('Job %s stage %s started',job_id,name)
                stage_start=time.perf_counter()
                # No SQL session/transaction is held during expensive inference.
                with attempt('legacy_'+name, job_id=job_id):
                    outputs=self.stages[name](ctx)
                with Session(self.engine) as session:
                    job=session.get(ProcessingJob,job_id)
                    if name=='procedure_reasoning':
                        procedure=import_procedure(session,job.video_id,ctx.data['procedure_path'])
                        ctx.data['procedure_id']=procedure.id
                    if name=='document_generation':
                        procedure=session.get(Procedure,ctx.data['procedure_id'])
                        procedure.docx_path=str(ctx.data['documents']['docx'].resolve())
                        procedure.pdf_path=str(ctx.data['documents']['pdf'].resolve())
                    self.record_outputs(session,job,outputs)
                    job.progress_percent=progress
                    session.commit()
                elapsed=time.perf_counter()-stage_start
                timeline.append(dict(stage=name,duration_seconds=elapsed,progress_percent=progress))
                save(workspace/'execution.json',dict(job_id=job_id,stages=timeline,status='processing'))
                log.info('Job %s stage %s completed in %.2fs',job_id,name,elapsed)
            with Session(self.engine) as session:
                job=session.get(ProcessingJob,job_id); job.status=job.video.status='completed'
                job.progress_percent=100; job.completed_at=utcnow(); job.error_message=None; session.commit()
            save(workspace/'execution.json',dict(job_id=job_id,stages=timeline,status='completed',
                total_seconds=(utcnow()-wall_started).total_seconds(),attempt_seconds=time.perf_counter()-started,
                procedure_id=ctx.data['procedure_id']))
        except Exception as error:
            # Detailed local traceback is never returned from HTTP endpoints.
            (workspace/'failure.log').write_text(traceback.format_exc(),encoding='utf-8')
            public=str(error) if isinstance(error,PipelineError) else 'Processing failed. See the local job log for details.'
            with Session(self.engine) as session:
                job=session.get(ProcessingJob,job_id); job.status=job.video.status='failed'
                job.error_message=public; job.completed_at=utcnow(); session.commit()
            save(workspace/'execution.json',dict(job_id=job_id,stages=timeline,status='failed',
                total_seconds=time.perf_counter()-started,error=public))
            log.error('Job %s failed (%s)',job_id,type(error).__name__)
        finally:
            if ctx:
                try: ctx.close()
                except Exception: log.warning('Job %s model release did not complete',job_id)


class Worker:
    def __init__(self, runner=None):
        if runner is None:
            from .pipeline_selection import runner_class
            runner=runner_class()()
        self.runner=runner
        self.stopping=threading.Event(); self.wakeup=threading.Event()
        self.thread=threading.Thread(target=self.loop,name='fyp-pipeline-worker',daemon=True)

    def start(self): self.thread.start()
    def notify(self): self.wakeup.set()
    def stop(self):
        self.stopping.set(); self.wakeup.set(); self.thread.join(timeout=10)

    def run_one(self):
        # Multiple Uvicorn instances still serialize GPU usage. No DB writes
        # occur before owning this lock. MySQL releases it if its connection dies.
        with self.runner.engine.connect() as lock_connection:
            if lock_connection.scalar(text('SELECT GET_LOCK(:name, 0)'),{'name':LOCK})!=1:
                return False
            try:
                with Session(self.runner.engine) as session:
                    # Owning the global lock proves no healthy worker is still
                    # executing these rows; preserve its files and fail explicitly.
                    for stale in session.scalars(select(ProcessingJob).where(ProcessingJob.status=='processing')):
                        stale.status=stale.video.status='failed'; stale.completed_at=utcnow()
                        stale.error_message='Processing was interrupted by an application restart.'
                    job=session.scalar(select(ProcessingJob).where(ProcessingJob.status=='queued')
                        .order_by(ProcessingJob.created_at,ProcessingJob.id).with_for_update().limit(1))
                    job_id=job.id if job else None
                    video_id=job.video_id if job else None
                    if job:
                        job.status=job.video.status='processing'
                        if job.started_at is None: job.started_at=utcnow()
                    session.commit()
                if job_id:
                    with attempt('pipeline_job', job_id=job_id, video_id=video_id) as timing:
                        self.runner.execute(job_id)
                        try:
                            with Session(self.runner.engine) as session:
                                current=session.get(ProcessingJob,job_id)
                                timing['status']=current.status if current and current.status in ('completed','failed') else 'incomplete'
                        except Exception:
                            timing['status']='unknown'
                            log.warning('Could not read final timing job status for %s',job_id)
                return bool(job_id)
            finally:
                lock_connection.execute(text('SELECT RELEASE_LOCK(:name)'),{'name':LOCK})

    def loop(self):
        while not self.stopping.is_set():
            try:
                if self.run_one(): continue
            except Exception as error:
                log.error('Pipeline queue unavailable (%s)',type(error).__name__)
            self.wakeup.wait(2); self.wakeup.clear()
