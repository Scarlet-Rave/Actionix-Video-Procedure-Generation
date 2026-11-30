from uuid import UUID
from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session
from ..database import get_session
from ..models import Video, ProcessingJob, Procedure, Artifact
from ..schemas.job import JobRead

router = APIRouter()


@router.post('/videos/{video_id}/jobs', response_model=JobRead, status_code=201)
def create_job(video_id: UUID, request: Request, session: Session = Depends(get_session)):
    video = session.scalar(select(Video).where(Video.id == str(video_id)).with_for_update())
    if video is None:
        raise HTTPException(404, 'Video not found')
    active = session.scalar(select(ProcessingJob.id).where(ProcessingJob.video_id == str(video_id),
                                  ProcessingJob.status.in_(['queued', 'processing'])))
    if video.status in ('queued', 'processing') or active:
        raise HTTPException(409, 'Video already has a queued or processing job')
    from ..services.pipeline.pipeline_selection import selected_mode
    if selected_mode() in ('hybrid_gemini','gemma12b','qwen_only') and video.original_filename.casefold().startswith('evaluationvideo'):
        raise HTTPException(409,'Formal evaluation videos cannot run in the hybrid DEVELOPMENT path')
    job = ProcessingJob(video_id=str(video_id), status='queued', current_stage=None, progress_percent=0)
    video.status = 'queued'
    session.add(job)
    session.commit()
    worker=getattr(request.app.state,'pipeline_worker',None)
    if worker: worker.notify()
    return job


@router.get('/jobs/{job_id}', response_model=JobRead)
def job(job_id: UUID, session: Session = Depends(get_session)):
    result = session.get(ProcessingJob, str(job_id))
    if result is None:
        raise HTTPException(404, 'Job not found')
    response=JobRead.model_validate(result)
    procedure_id=session.scalar(select(Procedure.id).join(Artifact,
        (Artifact.video_id==Procedure.video_id)&(Artifact.file_path==Procedure.source_json_path))
        .where(Artifact.processing_job_id==result.id,Artifact.artifact_type=='procedure_json'))
    response.procedure_id=UUID(procedure_id) if procedure_id else None
    from ..config import get_settings
    from ..services.pipeline.common import read
    progress=get_settings().output_directory/result.id/'progress.json'
    if progress.is_file():response.progress_detail=read(progress).get('detail')
    response.pipeline_generation,response.pipeline_mode=job_pipeline_metadata(progress.parent)
    return response


def job_pipeline_metadata(workspace):
    """Read existing job identity only; never backfill history from global config."""
    from ..services.pipeline.common import read
    try:
        official=workspace/'official_run.json'
        marker=workspace/'pipeline_generation.json'
        if official.is_file():
            value=read(official).get('pipeline_id')
            return (value,'official_evaluation') if isinstance(value,str) and value.strip() else (None,None)
        if marker.is_file():
            value=read(marker).get('generation')
            return (value,'development') if isinstance(value,str) and value.strip() else (None,None)
    except (OSError,ValueError,TypeError,AttributeError):
        pass
    return None,None


@router.post('/jobs/{job_id}/retry',response_model=JobRead,status_code=202)
def retry_job(job_id: UUID,request: Request,session: Session=Depends(get_session)):
    record=session.scalar(select(ProcessingJob).where(ProcessingJob.id==str(job_id)).with_for_update())
    if record is None: raise HTTPException(404,'Job not found')
    video=session.scalar(select(Video).where(Video.id==record.video_id).with_for_update())
    if record.status!='failed': raise HTTPException(409,'Only failed jobs can be retried')
    other=session.scalar(select(ProcessingJob.id).where(ProcessingJob.video_id==video.id,
        ProcessingJob.id!=record.id,ProcessingJob.status.in_(['queued','processing'])))
    if other: raise HTTPException(409,'Video already has an active job')
    from ..config import get_settings
    from ..services.pipeline.common import read
    from ..services.pipeline.pipeline_selection import generation
    workspace=get_settings().output_directory/record.id
    marker=workspace/'pipeline_generation.json'
    if (workspace/'execution.json').exists() and (not marker.exists() or read(marker).get('generation')!=generation()):
        raise HTTPException(409,'Historical job requires its preserved pipeline; cannot mix development generations')
    record.status=video.status='queued'; record.error_message=None; record.completed_at=None
    session.commit()
    worker=getattr(request.app.state,'pipeline_worker',None)
    if worker: worker.notify()
    return record
