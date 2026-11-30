"""Opt-in scan -> candidate events, separate from the pinned Phase 3B router."""
import asyncio
from fastapi import APIRouter, Depends, Request
from .recognition import FeatureRoute, connected_operation, uploaded_scan_source
from ..services.recognition_service import get_recognition_service, RecognitionFailure
from ..services.video_events import consolidate_scan
from ..schemas.video_events import EventTimeline
from ..services.processing_timing import timed

router=APIRouter(prefix='/recognition',tags=['recognition diagnostics'],route_class=FeatureRoute)


@timed('recognition')
async def scan_and_consolidate(source, service):
    raw_scan=await service.scan_video(source)
    try:
        # Bounded CPU-only work stays off the ASGI event loop.
        return await asyncio.to_thread(consolidate_scan,raw_scan)
    except ValueError as error:
        raise RecognitionFailure('Scan consolidation rejected inconsistent rank/source data: '+str(error)[:200]) from error


@router.post('/scan-video-events',response_model=EventTimeline)
async def scan_video_events(request: Request, source=Depends(uploaded_scan_source),
                            service=Depends(get_recognition_service)):
    return await connected_operation(request,scan_and_consolidate(source,service))

