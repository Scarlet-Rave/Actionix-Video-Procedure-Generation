"""Internal opt-in Phase-2 diagnostics; independent of jobs/upload processing."""
import asyncio
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from ..database import get_session
from ..schemas.recognition import RecognitionFeatures, RecognitionResult, RecognitionStatus
from ..schemas.video_clip import VideoClipRequest, VideoClipResult
from ..schemas.video_scan import VideoScanRequest, ScanResult
from ..services.recognition_service import (get_recognition_service, RecognitionUnavailable,
    RecognitionFailure, RecognitionBusy, RecognitionTimeout, RecognitionInputError, RecognitionScanError)


class FeatureRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()
        async def validated(request):
            try:
                return await handler(request)
            except RequestValidationError as error:
                # Do not echo thousands of inputs, NaN, or internal objects.
                return JSONResponse(status_code=422, content={'detail': [
                    {'loc': list(item['loc']), 'msg': item['msg'], 'type': item['type']}
                    for item in error.errors()[:10]]})
        return validated


router = APIRouter(prefix='/recognition', tags=['recognition diagnostics'], route_class=FeatureRoute)


@router.get('/status', response_model=RecognitionStatus)
async def status(service=Depends(get_recognition_service)):
    return service.status()


@router.post('/infer-features', response_model=RecognitionResult)
async def infer_features(body: RecognitionFeatures, request: Request, service=Depends(get_recognition_service)):
    return await connected_operation(request, service.infer(**body.model_dump()))


@router.post('/load', response_model=RecognitionStatus)
async def load_models(request: Request, service=Depends(get_recognition_service)):
    return await connected_operation(request, service.load())


def uploaded_clip_source(body: VideoClipRequest, session=Depends(get_session)):
    from ..services.video_clip_engine import resolve_uploaded_video
    try:
        source=resolve_uploaded_video(session,body.video_id)
        source.update(segment_start_seconds=body.segment_start_seconds,segment_end_seconds=body.segment_end_seconds)
        return source
    finally:
        # Release this read-only DB transaction before waiting for GPU work.
        session.rollback()


@router.post('/infer-video-clip',response_model=VideoClipResult)
async def infer_video_clip(request: Request, source=Depends(uploaded_clip_source), service=Depends(get_recognition_service)):
    return await connected_operation(request,service.infer_video_clip(source))


def uploaded_scan_source(body: VideoScanRequest, session=Depends(get_session)):
    from ..services.video_clip_engine import resolve_uploaded_video
    try:
        source=resolve_uploaded_video(session,body.video_id)
        source['stride_seconds']=body.stride_seconds
        return source
    finally:
        session.rollback()


@router.post('/scan-video',response_model=ScanResult)
async def scan_video(request: Request, source=Depends(uploaded_scan_source), service=Depends(get_recognition_service)):
    return await connected_operation(request,service.scan_video(source))


async def connected_operation(request, operation):
    task = asyncio.create_task(operation)
    try:
        while not task.done():
            await asyncio.wait({task}, timeout=.1)
            if not task.done() and await request.is_disconnected():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                raise HTTPException(499, 'Recognition cancelled because the client disconnected')
        return await task
    except RecognitionScanError as error:
        raise HTTPException(error.status_code,error.detail) from error
    except RecognitionUnavailable as error:
        raise HTTPException(503, str(error)) from error
    except RecognitionFailure as error:
        raise HTTPException(500, str(error)) from error
    except RecognitionBusy as error:
        raise HTTPException(409, str(error)) from error
    except RecognitionTimeout as error:
        raise HTTPException(504, str(error)) from error
    except RecognitionInputError as error:
        raise HTTPException(error.status_code,str(error)) from error
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
