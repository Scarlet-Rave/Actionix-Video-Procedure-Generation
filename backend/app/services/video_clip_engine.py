"""One private uploaded-file operation; no jobs, output files or segmentation."""
from pathlib import Path, PureWindowsPath
import math
from uuid import UUID
from .recognition_runtime import file_sha
from .video_clip_runtime import ClipRuntimeIntegrity


class ClipInputError(ValueError):
    def __init__(self, detail, status_code=400):
        super().__init__(detail); self.status_code=status_code


def safe_source(source):
    from .upload_service import ALLOWED_EXTENSIONS
    root=Path(source['upload_root']).resolve(); raw=Path(source['path'])
    path=raw.resolve()
    if raw.is_symlink() or path.parent!=root or path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ClipInputError('Stored source is not an allowed uploaded video')
    if not path.is_file(): raise ClipInputError('Uploaded video file not found',404)
    UUID(source['video_id'])
    return path


def duration_from_headers(path):
    import av
    try:
        with av.open(str(path)) as container:
            stream=container.streams.video[0]
            # Container duration can include a longer audio track. Do not use it
            # to authorize an interval beyond the actual video track.
            if stream.duration is None or stream.time_base is None:
                raise ClipInputError('Video track duration is unavailable; interval cannot be verified')
            duration=float(stream.duration*stream.time_base)
            if not math.isfinite(duration) or duration<=0: raise ClipInputError('Video duration is unavailable or invalid')
            return duration
    except ClipInputError: raise
    except Exception as error: raise ClipInputError('Uploaded file has no readable video duration') from error


def fingerprint(path):
    value=path.stat()
    return value.st_size,value.st_mtime_ns,value.st_dev,value.st_ino


class VideoClipEngine:
    def __init__(self, core, device, emit, *, integrity=None, encoder_factory=None, probe=None):
        self.core=Path(core); self.device=str(device); self.emit=emit
        self.integrity=integrity or ClipRuntimeIntegrity(self.core.parent)
        self.encoder_factory=encoder_factory; self.probe=probe or duration_from_headers
        self.encoder=None

    def status(self, state, phase):
        self.emit({'kind':'clip_progress','encoder':dict(state=state,phase=phase,
                    device=self.device if self.encoder is not None else None)})

    def run(self, source, recognition):
        self.status('loaded' if self.encoder else 'not_loaded','source_verification')
        path=safe_source(source)
        start,end=source['segment_start_seconds'],source['segment_end_seconds']
        if isinstance(start,bool) or isinstance(end,bool) or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in (start,end)) or not 0<=start<end:
            raise ClipInputError('Invalid finite clip interval',422)
        before=fingerprint(path); source_sha=file_sha(path)
        duration=self.probe(path)
        if not math.isfinite(duration) or duration<=0: raise ClipInputError('Invalid video duration')
        if end>duration: raise ClipInputError('Requested interval exceeds video duration ('+str(duration)+' seconds)',422)
        self.status('loading' if self.encoder is None else 'loaded','encoder_runtime_integrity_verification')
        self.integrity.verify()
        if self.encoder is None:
            self.status('loading','videomae_loading')
            if self.encoder_factory is None:
                from .video_clip_features import CoreVideoMAEFeatures
                self.encoder=CoreVideoMAEFeatures(self.core,self.device)
            else: self.encoder=self.encoder_factory(self.core,self.device)
        self.status('extracting','decoding_preprocessing_encoder_forward')
        try:
            features,clip,identity=self.encoder.extract(path,start,end)
        except ValueError as error:
            # Structural/representation failures remain server integrity errors.
            # A missing in-interval frame is an explicit frozen decoder input error.
            from .video_clip_features import ClipDecodingError
            if isinstance(error,ClipDecodingError):
                raise ClipInputError('Uploaded clip has no usable in-interval decoded frames') from error
            raise
        self.status('loaded','classifier_inference')
        result=recognition.predict(**features)
        self.integrity.verify()
        try:
            changed=path.is_symlink() or path.resolve().parent!=Path(source['upload_root']).resolve() or fingerprint(path)!=before or file_sha(path)!=source_sha
        except OSError: changed=True
        if changed: raise ClipInputError('Uploaded source changed during clip recognition',409)
        identity['runtime_manifest_sha256']=self.integrity.expected_sha
        self.status('loaded','idle')
        return dict(format='CORE_VIDEO_CLIP_RECOGNITION_V1',
                    video=dict(video_id=source['video_id'],source_sha256=source_sha,duration_seconds=duration),
                    requested_segment=dict(start=start,end=end),encoder_clip=clip,recognition=result,
                    feature_identity=identity,
                    integrity=dict(training=False,VideoMAE_executed=True,video_decoding=True,
                        GT_used_for_prediction=False,files_written=False,source_before_after_verified=True,
                        feature_cache_written=False,historical_artifacts_verified=False))

    def idle(self):
        self.status('loaded' if self.encoder else 'not_loaded','idle')

    def close(self):
        if self.encoder is not None: self.encoder.close(); self.encoder=None


def resolve_uploaded_video(session, video_id):
    from fastapi import HTTPException
    from ..models import Video
    from ..config import get_settings
    from .project_paths import resolve_project_path
    from .upload_service import ALLOWED_EXTENSIONS
    row=session.get(Video,str(video_id))
    if row is None: raise HTTPException(404,'Video not found')
    root=get_settings().upload_directory.resolve()
    try:
        path=resolve_project_path(row.file_path)
        # Existing resolver allows old native absolute files generally. Narrow
        # this endpoint to the actual upload store and DB-bound basename.
        if (not row.stored_filename or Path(row.stored_filename).name!=row.stored_filename
                or PureWindowsPath(row.stored_filename).name!=row.stored_filename
                or path.is_symlink() or path.resolve().parent!=root or path.name!=row.stored_filename
                or path.suffix.lower() not in ALLOWED_EXTENSIONS):
            raise ValueError('Invalid stored upload binding')
        if not path.is_file(): raise HTTPException(404,'Uploaded video file not found')
        return dict(video_id=str(row.id),path=str(path.resolve()),upload_root=str(root))
    except (ValueError,OSError) as error:
        raise HTTPException(400,'Stored video is not an allowed uploaded file') from error
