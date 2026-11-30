"""Sequential orchestration of unchanged Phase 3A; never a temporal segmenter."""
from fractions import Fraction
import math
from .video_clip_engine import safe_source, ClipInputError
from .recognition_runtime import file_sha
from ..schemas.video_clip import VideoClipResult

MAX_WINDOWS = 10000


def generate_windows(duration, stride=1., window=2.):
    for value in (duration, stride, window):
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
            raise ClipInputError('Duration/stride/window must be finite numbers', 422)
    if duration <= 0 or window != 2. or not 0 < stride <= window:
        raise ClipInputError('Require positive duration and 0 < stride <= frozen 2-second window', 422)
    d, s, w = (Fraction(str(v)) for v in (duration, stride, window))
    if d <= w:
        return [dict(start=0., end=float(d))]
    count = int((d-w)//s)+1
    tail = (count-1)*s != d-w
    if count+int(tail) > MAX_WINDOWS:
        raise ClipInputError('Scan exceeds 10000-window operational limit; no windows were dropped', 422)
    starts = [i*s for i in range(count)]
    if tail:
        starts.append(d-w)
    return [dict(start=float(a), end=float(a+w)) for a in starts]


class ScanWindowError(Exception):
    def __init__(self, detail, *, status_code=500, integrity_failure=False):
        self.detail = detail
        self.status_code = status_code
        self.integrity_failure = integrity_failure
        super().__init__(detail['message'])


def failure_detail(index, interval, category, message):
    return dict(failed_window_index=index, failed_requested_segment=interval,
                error_category=category, message=message)


class VideoScanEngine:
    def __init__(self, clip_engine, emit, integrity=None):
        self.clip = clip_engine
        self.emit = emit
        if integrity is None:
            from .video_scan_runtime import ScanRuntimeIntegrity
            integrity = ScanRuntimeIntegrity(self.clip.core.parent)
        self.integrity = integrity

    def run(self, source, recognition):
        index, interval, total = None, None, 0
        try:
            self.integrity.verify()
            # Phase 3A owns path checks, header probing and source hashing.
            path = safe_source(source)
            duration = self.clip.probe(path)
            windows = generate_windows(duration, source['stride_seconds'])
            total = len(windows)
            shared, video = None, None
            for index, interval in enumerate(windows):
                self.emit(dict(kind='scan_progress', scan=dict(state='running', video_id=source['video_id'],
                    current_window=index, total_windows=total, completed_windows=index,
                    progress=index/total, current_requested_segment=interval, last_error=None)))
                clip_source = {k:source[k] for k in ('video_id','path','upload_root')}
                clip_source.update(segment_start_seconds=interval['start'], segment_end_seconds=interval['end'])
                result = VideoClipResult.model_validate(self.clip.run(clip_source, recognition)).model_dump(mode='json')
                if result['requested_segment'] != interval:
                    raise ValueError('Phase 3A returned a different requested interval')
                if video is None:
                    video = result['video']
                elif result['video'] != video:
                    raise ClipInputError('Uploaded source identity/duration changed between scan windows', 409)
                identity = {k:result['recognition'][k] for k in ('model_identity','coverage')}
                if shared is None:
                    shared = identity
                elif shared != identity:
                    raise ValueError('Recognition model identity changed between scan windows')
                prediction = {k:result['recognition'][k] for k in ('verb','noun','raw_action','fused_action')}
                # Stream one compact window through IPC; avoid a huge stdout line.
                self.emit(dict(kind='scan_window', window=dict(window_index=index,
                    requested_segment=interval, encoder_clip=result['encoder_clip'],
                    prediction=prediction, feature_identity=result['feature_identity'])))
                self.emit(dict(kind='scan_progress', scan=dict(state='running', video_id=source['video_id'],
                    current_window=index, total_windows=total, completed_windows=index+1,
                    progress=(index+1)/total, current_requested_segment=interval, last_error=None)))
            self.integrity.verify()
            if file_sha(path) != video['source_sha256']:
                raise ClipInputError('Uploaded source changed before scan completion', 409)
            return dict(format='CORE_VIDEO_RECOGNITION_SCAN_V1', video=video,
                scan_policy=dict(window_seconds=2., stride_seconds=source['stride_seconds'],
                                 overlap_seconds=2.-source['stride_seconds'], window_count=total),
                **shared, integrity=dict(training=False, GT_used_for_prediction=False, weights_tuned=False,
                    thresholds_used=False, VideoMAE_executed=True, video_decoding=True,
                    feature_cache_written=False, files_written=False, temporal_merging=False,
                    temporal_smoothing=False, source_identity_verified=True,
                    scan_runtime_manifest_sha256=self.integrity.expected_sha))
        except Exception as error:
            category = ('invalid_input' if isinstance(error, ClipInputError) else
                        'cuda_out_of_memory' if type(error).__name__=='OutOfMemoryError' else
                        'integrity_or_contract_failure' if isinstance(error, ValueError) else 'runtime_failure')
            message = ('GPU memory exhausted; no precision/model/device fallback or automatic retry'
                       if category=='cuda_out_of_memory' else str(error)[:300])
            raise ScanWindowError(failure_detail(index, interval, category, message),
                status_code=error.status_code if isinstance(error, ClipInputError) else 500,
                integrity_failure=isinstance(error, ValueError) and not isinstance(error, ClipInputError)) from error

