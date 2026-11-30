from pathlib import Path
import re
from uuid import UUID
from fastapi import APIRouter, Depends, HTTPException, Request, UploadFile, File, Query
from fastapi.responses import FileResponse, Response
from sqlalchemy import select
from sqlalchemy.orm import Session
from ..config import get_settings
from ..database import get_session
from ..models import Video
from ..schemas.video import VideoRead
from ..services.upload_service import upload_names, save_upload

router = APIRouter()


@router.post('/videos', response_model=VideoRead, status_code=201)
def upload_video(file: UploadFile = File(...), session: Session = Depends(get_session)):
    saved = None
    try:
        original, stored = upload_names(file.filename)
        if file.content_type and not (file.content_type.startswith('video/') or file.content_type == 'application/octet-stream'):
            raise ValueError('Unsupported content type')
        settings = get_settings()
        saved = save_upload(file.file, settings.upload_directory, stored, settings.max_upload_bytes)
        video = Video(original_filename=original, stored_filename=stored, file_path=str(saved), status='uploaded')
        session.add(video)
        session.commit()
        return video
    except ValueError as error:
        session.rollback()
        if saved:
            saved.unlink(missing_ok=True)
        raise HTTPException(400, str(error)) from error
    except Exception:
        session.rollback()
        if saved:
            saved.unlink(missing_ok=True)
        raise
    finally:
        file.file.close()


@router.get('/videos', response_model=list[VideoRead])
def videos(limit: int = Query(50, ge=1, le=100), offset: int = Query(0, ge=0), session: Session = Depends(get_session)):
    return session.scalars(select(Video).order_by(Video.uploaded_at.desc(), Video.id).limit(limit).offset(offset)).all()


# Browsers can seek these containers natively when the stream codec is supported.
PLAYBACK_TYPES = {'.mp4': 'video/mp4', '.m4v': 'video/mp4', '.mov': 'video/quicktime', '.webm': 'video/webm'}
SINGLE_BYTE_RANGE = re.compile(r'bytes=(?:[0-9]{1,19}-[0-9]{0,19}|-[0-9]{1,19})')


@router.api_route('/videos/{video_id}/media', methods=['GET', 'HEAD'])
def video_media(video_id: UUID, request: Request, session: Session = Depends(get_session)):
    from ..services.video_clip_engine import resolve_uploaded_video

    source = resolve_uploaded_video(session, video_id)
    path = Path(source['path'])
    mime = PLAYBACK_TYPES.get(path.suffix.lower())
    if mime is None:
        raise HTTPException(415, 'Video preview unavailable for this format')
    try:
        stat = path.stat()
    except OSError as error:
        raise HTTPException(404, 'Uploaded video file not found') from error
    if stat.st_size <= 0:
        raise HTTPException(404, 'Uploaded video is empty')
    byte_range = request.headers.get('range')
    if byte_range is not None:
        valid = SINGLE_BYTE_RANGE.fullmatch(byte_range)
        if valid:
            start, end = byte_range[6:].split('-')
            valid = (int(start) < stat.st_size and (not end or int(start) <= int(end))) if start else int(end) > 0
        if not valid:
            raise HTTPException(416, 'Invalid video byte range', headers={
                'Content-Range': f'bytes */{stat.st_size}', 'Accept-Ranges': 'bytes'})
    return FileResponse(path, media_type=mime, stat_result=stat, headers={
        'Cache-Control': 'private, no-cache', 'X-Content-Type-Options': 'nosniff'})


@router.get('/videos/{video_id}/thumbnail', response_class=Response,
            responses={200: {'content': {'image/jpeg': {}}}})
def video_thumbnail(video_id: UUID, start: float = Query(ge=0, le=604800, allow_inf_nan=False),
                    end: float = Query(gt=0, le=604800, allow_inf_nan=False),
                    session: Session = Depends(get_session)):
    from ..services.video_clip_engine import resolve_uploaded_video
    from ..services.video_thumbnail import ThumbnailBusy, ThumbnailUnavailable, thumbnail

    if start >= end:
        raise HTTPException(400, 'Thumbnail interval must have a start before its end')
    try:
        source = resolve_uploaded_video(session, video_id)
    finally:
        session.rollback()
    try:
        image, timestamp = thumbnail(str(video_id), Path(source['path']), start, end)
    except ThumbnailUnavailable as error:
        raise HTTPException(422, 'No source frame available inside the step interval') from error
    except ThumbnailBusy as error:
        raise HTTPException(503, 'Thumbnail service is busy') from error
    return Response(image, media_type='image/jpeg', headers={
        'Cache-Control': 'private, no-store', 'X-Content-Type-Options': 'nosniff',
        'X-Frame-Time-Seconds': str(timestamp)})


@router.get('/videos/{video_id}', response_model=VideoRead)
def video(video_id: UUID, session: Session = Depends(get_session)):
    result = session.get(Video, str(video_id))
    if result is None:
        raise HTTPException(404, 'Video not found')
    return result
