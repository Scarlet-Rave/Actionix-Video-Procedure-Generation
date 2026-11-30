"""Opt-in feature-only boundary around the unchanged frozen Core adapter."""
import hashlib
import importlib
import json
import logging
import os
from pathlib import Path
import sys
import asyncio
import math
from contextlib import nullcontext
from time import monotonic
from ..schemas.recognition import RecognitionFeatures, RecognitionResult, RecognitionStatus

LOG = logging.getLogger(__name__)
CORE = Path(__file__).resolve().parents[3] / 'procedural_models_core_v3'
FORMAT = 'CORE_BEST_HEAD_INFERENCE_V1'
LOCK_SHA = 'aeb7fca6ae103ca06560930ee338d6aee080a808044a9e3cbbbcd2e5a54b3821'
SHAPES = {'verb_feature': (384,), 'action_feature': (8, 384), 'noun_feature': (8, 2, 2, 384)}


class RecognitionUnavailable(RuntimeError):
    pass


class RecognitionFailure(RuntimeError):
    pass


class RecognitionBusy(RuntimeError):
    pass


class RecognitionTimeout(RuntimeError):
    pass


class RecognitionInputError(RuntimeError):
    def __init__(self, detail, status_code=400):
        super().__init__(detail); self.status_code=status_code


class RecognitionScanError(RuntimeError):
    def __init__(self, detail, status_code=500):
        super().__init__(detail['message'])
        self.detail, self.status_code = detail, status_code


def enabled():
    # Separate opt-in, never consulted by upload routing or stored in old jobs.
    return os.environ.get('CORE_BEST_HEAD_API_ENABLED', '').lower() == 'true'


def import_frozen_adapter(progress=None, *, offline=False, _integrity=None):
    """Minimal bridge for Core's existing script-style absolute imports."""
    phase = lambda name: progress.phase(name) if progress is not None else nullcontext()
    with phase('input_lock_loading'):
        lock_path = CORE / 'BEST_HEAD_INFERENCE_V1_LOCK.json'
        if hashlib.sha256(lock_path.read_bytes()).hexdigest() != LOCK_SHA:
            raise ValueError('Pinned best-head adapter lock SHA mismatch')
        lock = json.loads(lock_path.read_text(encoding='utf-8-sig'))
    # Verify the runtime import closure BEFORE executing any Core code. The
    # historical 169-file preparation inventory is reserved for the offline CLI.
    with phase('frozen_source_verification'):
        if offline:
            source_files = lock['source_files_sha256']
        else:
            from .recognition_runtime import RuntimeIntegrity
            verifier = _integrity or RuntimeIntegrity(CORE, LOCK_SHA, progress=progress)
            verifier.verify()
            source_files = {n: s['sha256'] for n, s in verifier.profile['artifacts'].items() if s['role'] == 'inference_code'}
        for name, expected in source_files.items():
            path = (CORE / name).resolve()
            if not path.is_relative_to(CORE.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError('Frozen Core source SHA mismatch: ' + name)
    # Fail closed if another script package has already claimed these names.
    for name in source_files:
        if '/' in name or '\\' in name or not name.endswith('.py'):
            continue
        module = sys.modules.get(Path(name).stem)
        if module is not None and Path(getattr(module, '__file__', '')).resolve() != (CORE / name).resolve():
            raise ValueError('Conflicting Core module import: ' + Path(name).stem)
    if str(CORE) not in sys.path:
        sys.path.insert(0, str(CORE))
    with phase('python_module_imports'):
        module = importlib.import_module('best_head_inference')
    if Path(module.__file__).resolve() != (CORE / 'best_head_inference.py').resolve() or module.FORMAT != FORMAT:
        raise ValueError('Incorrect frozen adapter module identity')
    return module


def make_adapter(progress=None):
    # Reuse original models, loaders and fusion; choose the runtime dependency
    # guard instead of the historical whole-project non-mutation audit.
    from .recognition_runtime import RuntimeIntegrity, RuntimeAdapter
    verifier = RuntimeIntegrity(CORE, LOCK_SHA, progress=progress)
    module = import_frozen_adapter(progress, _integrity=verifier)
    from .recognition_loading import instrument_frozen_loading
    telemetry = instrument_frozen_loading(module, progress) if progress is not None else nullcontext()
    with verifier.online_scope(module), telemetry:
        instance = module.BestHeadInference(device=None)
    verifier.progress = None  # prediction must not emit loading telemetry
    return RuntimeAdapter(instance, module, verifier)


def validate_features(values):
    import numpy as np
    import torch
    if set(values) != set(SHAPES):
        raise ValueError('All three independent feature representations are required')
    result = {}
    for name, shape in SHAPES.items():
        value = values[name]
        if isinstance(value, torch.Tensor):
            if value.dtype != torch.float32 or tuple(value.shape) != shape or not torch.isfinite(value).all():
                raise ValueError(name + ' requires finite float32 exact shape ' + str(shape))
        elif isinstance(value, np.ndarray):
            if value.dtype != np.float32 or value.shape != shape or not np.isfinite(value).all():
                raise ValueError(name + ' requires finite float32 exact shape ' + str(shape))
        else:
            raise ValueError(name + ' must be an independent float32 array/tensor')
        result[name] = value
    return result


def validate_result(result, device):
    validated = RecognitionResult.model_validate(result)
    if validated.model_identity.get('format') != FORMAT or validated.model_identity.get('input_lock_sha256') != LOCK_SHA:
        raise ValueError('Prediction model identity differs from the pinned adapter')
    if validated.model_identity.get('device') != device:
        raise ValueError('Prediction device metadata differs from loaded adapter')
    return validated.model_dump(mode='json')


def json_features(features):
    """Small CPU input validation only; never import/initialize Torch in ASGI."""
    import numpy as np
    values = {}
    if set(features) != set(SHAPES):
        raise ValueError('All three independent feature representations are required')
    torch = sys.modules.get('torch')
    for name, value in features.items():
        if torch is not None and isinstance(value, torch.Tensor):
            if value.device.type != 'cpu' or value.dtype != torch.float32:
                raise ValueError(name + ' requires a CPU float32 input tensor')
            value = value.detach().numpy()
        if isinstance(value, np.ndarray):
            if value.dtype != np.float32 or value.shape != SHAPES[name] or not np.isfinite(value).all():
                raise ValueError(name + ' requires finite float32 exact shape ' + str(SHAPES[name]))
            value = value.tolist()
        values[name] = value
    return RecognitionFeatures.model_validate(values).model_dump(mode='json')


class RecognitionService:
    """Event-loop owned supervisor; blocking frozen code lives in one child.

    No model/hash lock is shared with status. A second inference fails busy
    instead of consuming a thread waiting behind a potentially stuck request.
    """
    def __init__(self, enabled_check=None, timeout_seconds=None, launcher=None, load_timeout_seconds=None, scan_timeout_seconds=None):
        self._enabled = enabled_check or enabled
        self.timeout = float(timeout_seconds if timeout_seconds is not None else
                             os.environ.get('CORE_BEST_HEAD_INFERENCE_TIMEOUT_SECONDS',
                                            os.environ.get('CORE_BEST_HEAD_REQUEST_TIMEOUT_SECONDS', '540')))
        self.load_timeout = float(load_timeout_seconds if load_timeout_seconds is not None else
                                  os.environ.get('CORE_BEST_HEAD_LOAD_TIMEOUT_SECONDS', '180'))
        for name, value in (('loading', self.load_timeout), ('inference', self.timeout)):
            if not math.isfinite(value) or not 0 < value <= 3600:
                raise ValueError('Recognition ' + name + ' deadline must be finite, >0 and <=3600 seconds')
        self.scan_timeout = float(scan_timeout_seconds if scan_timeout_seconds is not None else
                                  os.environ.get('CORE_VIDEO_SCAN_TIMEOUT_SECONDS', '3600'))
        if not math.isfinite(self.scan_timeout) or not 0 < self.scan_timeout <= 86400:
            raise ValueError('Scan deadline must be finite, >0 and <=86400 seconds')
        from ..schemas.recognition import ScanStatus
        self._scan = ScanStatus().model_dump()
        self._launcher = launcher
        self._process = None
        self._task = None
        self._busy = False
        self._closing = False
        self._blocked = False
        self._state = 'not_loaded'
        self._device = None
        self._last_error = None
        self._loaded = False
        self._encoder = dict(state='not_loaded',phase='not_loaded',device=None)
        self._loading_phase = None
        self._loading_started = None
        self._loading_elapsed = 0.
        self._loading_phase_started = None
        self._loading_phase_elapsed = 0.
        self._loading_timings = {}

    def status(self):
        # Snapshot only: no model access, filesystem hashes, mutex or IPC wait.
        active = self._enabled()
        state = 'disabled' if not active else self._state
        live = self._process is not None and self._process.returncode is None
        if state == 'loaded' and not live:
            state = 'failed'
        return RecognitionStatus(enabled=active, ready=state == 'loaded' and not self._busy, state=state,
                                 device=self._device if live else None, busy=self._busy,
                                 last_error=self._last_error, load_timeout_seconds=self.load_timeout,
                                 inference_timeout_seconds=self.timeout, loading_phase=self._loading_phase,
                                 loading_elapsed_seconds=self._elapsed_loading(),
                                 loading_phase_elapsed_seconds=self._elapsed_loading_phase(),
                                 loading_phase_timings=self._loading_timings, encoder=self._encoder,
                                 scan=self._scan, scan_timeout_seconds=self.scan_timeout)

    def _elapsed_loading(self):
        return max(0., monotonic() - self._loading_started) if self._loading_started is not None else self._loading_elapsed

    def _elapsed_loading_phase(self):
        return max(0., monotonic() - self._loading_phase_started) if self._loading_phase_started is not None else self._loading_phase_elapsed

    async def _launch(self):
        if self._launcher is not None:
            return await self._launcher()
        env = os.environ.copy()
        backend = str(Path(__file__).resolve().parents[2])
        env['PYTHONPATH'] = backend + os.pathsep + env.get('PYTHONPATH', '')
        # -B prevents bytecode writes into frozen source directories.
        return await asyncio.create_subprocess_exec(
            sys.executable, '-B', '-m', 'app.services.recognition_worker',
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=None, env=env, limit=1024 * 1024)

    async def _exchange(self, operation, features=None):
        process = self._process
        scan_windows = []
        message = {'op': operation}
        if operation in ('infer','infer-video-clip','scan-video'):
            message['features'] = features
        process.stdin.write((json.dumps(message, allow_nan=False) + '\n').encode())
        await process.stdin.drain()
        while True:
            line = await process.stdout.readline()
            if not line:
                raise RuntimeError('Recognition worker exited without a result')
            message = json.loads(line)
            kind = message.get('kind')
            if kind == 'worker_ready' and operation == 'load':
                imports = float(message.get('worker_import_seconds', 0))
                if not math.isfinite(imports) or imports < 0:
                    raise ValueError('Invalid worker import timing')
                self._loading_timings['worker_module_imports'] = dict(calls=1, total_seconds=imports, max_seconds=imports)
                elapsed = self._elapsed_loading()
                self._loading_timings['startup_to_first_message'] = dict(calls=1, total_seconds=elapsed, max_seconds=elapsed)
            elif kind == 'loading_progress' and operation == 'load':
                from ..schemas.recognition import LoadingProgress
                progress = LoadingProgress.model_validate(message)
                self._loading_phase = progress.phase
                self._loading_phase_started = monotonic() - progress.phase_elapsed_seconds
                self._loading_timings.update({k: v.model_dump() for k, v in progress.timings.items()})
                LOG.debug('Recognition loading phase=%s elapsed=%.3fs', progress.phase, self._elapsed_loading())
            elif kind == 'phase':
                phase = message.get('state')
                if phase != ('loading' if operation == 'load' else 'inferencing'):
                    raise ValueError('Invalid recognition worker phase')
                device = message.get('device')
                if device not in (None, 'cpu', 'cuda'):
                    raise ValueError('Invalid recognition worker device')
                self._state = phase
                self._device = device
                LOG.info('Recognition worker phase=%s device=%s', phase, device)
            elif kind == 'loaded' and operation == 'load':
                if (message.get('device') not in ('cpu', 'cuda') or message.get('format') != FORMAT
                        or message.get('input_lock_sha256') != LOCK_SHA):
                    raise ValueError('Invalid loaded worker device/identity')
                self._device = message['device']
                self._loaded = True
                self._state = 'loaded'
                LOG.info('Recognition loaded in %.3fs; phase timings retained in status', self._elapsed_loading())
                return
            elif kind == 'clip_progress' and operation in ('infer-video-clip','scan-video'):
                from ..schemas.video_clip import ClipProgress
                self._encoder=ClipProgress.model_validate(message).encoder.model_dump()
            elif kind == 'scan_progress' and operation == 'scan-video':
                from ..schemas.recognition import ScanStatus
                progress = ScanStatus.model_validate(message['scan'])
                if (progress.state != 'running' or progress.video_id != features['video_id']
                        or progress.completed_windows != len(scan_windows) or progress.total_windows < 1
                        or progress.progress != progress.completed_windows/progress.total_windows
                        or progress.completed_windows > progress.total_windows
                        or progress.current_window not in (len(scan_windows),len(scan_windows)-1)
                        or progress.current_window is None or progress.current_window >= progress.total_windows
                        or self._scan['total_windows'] not in (0,progress.total_windows)):
                    raise ValueError('Invalid scan progress ownership/counts')
                self._scan = progress.model_dump()
            elif kind == 'scan_window' and operation == 'scan-video':
                from ..schemas.video_scan import ScanWindow
                window=ScanWindow.model_validate(message['window'])
                if (window.window_index != len(scan_windows) or len(scan_windows)>=10000
                        or window.window_index != self._scan['current_window']
                        or window.requested_segment.model_dump() != self._scan['current_requested_segment']):
                    raise ValueError('Scan result duplicated or out of order')
                scan_windows.append(window.model_dump(mode='json'))
            elif kind == 'scan_complete' and operation == 'scan-video':
                from ..schemas.video_scan import ScanResult
                if self._scan['completed_windows']!=len(scan_windows) or self._scan['total_windows']!=len(scan_windows):
                    raise ValueError('Scan completed without a complete progress inventory')
                result=ScanResult.model_validate(dict(message['result'],windows=scan_windows)).model_dump(mode='json')
                if result['video']['video_id'] != features['video_id'] or result['scan_policy']['stride_seconds'] != features['stride_seconds']:
                    raise ValueError('Scan source/policy mismatch')
                identity=result['model_identity']
                if identity.get('format')!=FORMAT or identity.get('input_lock_sha256')!=LOCK_SHA or identity.get('device')!=self._device:
                    raise ValueError('Scan prediction model identity differs')
                self._scan.update(state='completed', completed_windows=len(scan_windows), progress=1., last_error=None)
                return result
            elif kind == 'scan_error' and operation == 'scan-video':
                from ..schemas.video_scan import ScanFailureDetail
                detail=ScanFailureDetail.model_validate(message['detail']).model_dump(mode='json')
                status=message['status_code']
                if status not in (400,404,409,422,500): raise ValueError('Invalid scan error status')
                if message.get('integrity_failure') is True: self._blocked=True
                raise RecognitionScanError(detail,status)
            elif kind == 'client_error' and operation == 'infer-video-clip':
                status=message.get('status_code')
                if status not in (400,404,409,422): raise ValueError('Invalid clip error status')
                raise RecognitionInputError(str(message['detail'])[:500],status)
            elif kind == 'result' and operation == 'infer-video-clip':
                from ..schemas.video_clip import VideoClipResult
                result=VideoClipResult.model_validate(message['result']).model_dump(mode='json')
                validate_result(result['recognition'],self._device)
                return result
            elif kind == 'result' and operation == 'infer':
                return validate_result(message['result'], self._device)
            elif kind == 'error':
                LOG.error('Recognition worker failed (%s): %.300s', message.get('error_type'), message.get('reason'))
                if message.get('integrity_failure') is True:
                    self._blocked = True
                if operation=='infer-video-clip' and message.get('error_type')=='OutOfMemoryError':
                    raise RecognitionFailure('Clip GPU memory exhausted; no precision/device fallback was performed')
                raise RecognitionFailure('Frozen recognition failed; inspect server logs')
            else:
                raise ValueError('Invalid recognition worker response')

    async def _load_worker(self):
        # Process startup, imports, integrity verification and all three model
        # constructors belong only to the loading deadline.
        self._loading_started = monotonic()
        self._loading_phase = 'subprocess_startup'
        self._loading_phase_started = self._loading_started
        self._loading_timings = {}
        try:
            if self._process is not None:
                await self._stop_worker()
            self._process = await self._launch()
            duration = self._elapsed_loading()
            self._loading_timings['subprocess_startup'] = dict(calls=1, total_seconds=duration, max_seconds=duration)
            self._loading_phase = 'worker_bootstrap_and_imports'
            self._loading_phase_started = monotonic()
            await self._exchange('load')
            self._loading_phase = 'loaded'
            self._loading_phase_started = None
            self._loading_phase_elapsed = 0.
        finally:
            self._loading_elapsed = self._elapsed_loading()
            self._loading_phase_elapsed = self._elapsed_loading_phase()
            self._loading_started = None
            self._loading_phase_started = None

    async def _stop_worker(self, force=True):
        process = self._process
        if process is None:
            return
        try:
            if process.returncode is None and not force:
                try:
                    process.stdin.write(b'{"op":"close"}\n')
                    await asyncio.wait_for(process.stdin.drain(), .25)
                    await asyncio.wait_for(process.wait(), .5)
                except (TimeoutError, OSError, RuntimeError):
                    pass
            if process.returncode is None:
                try:
                    process.terminate()
                except ProcessLookupError:
                    pass
                try:
                    await asyncio.wait_for(process.wait(), 2)
                except TimeoutError:
                    process.kill()
                    await asyncio.wait_for(process.wait(), 1)
        finally:
            if process.stdin is not None:
                process.stdin.close()
            if process.returncode is not None:
                self._process = None
                self._device = None
                self._loaded = False
                self._encoder = dict(state='not_loaded',phase='not_loaded',device=None)
            else:
                # Never start a second model worker while an old one survives.
                self._blocked = True
                self._last_error = 'Worker termination failed; backend restart required'

    async def _operate(self, features=None, clip=None, scan=None):
        if not self._enabled() or self._closing:
            raise RecognitionUnavailable('Feature recognition is disabled or shutting down')
        if self._busy:
            raise RecognitionBusy('Recognition is already loading or inferencing; no request was queued')
        if self._blocked:
            raise RecognitionFailure('Recognition failed closed; inspect server logs and restart')
        values = json_features(features) if features is not None else None
        self._busy = True
        self._task = asyncio.current_task()
        self._last_error = None
        if scan is not None:
            from ..schemas.recognition import ScanStatus
            self._scan=ScanStatus(state='running',video_id=scan['video_id']).model_dump()
        try:
            live = self._process is not None and self._process.returncode is None
            if not self._loaded or not live:
                self._loaded = False
                self._device = None
                self._state = 'loading'
                await asyncio.wait_for(self._load_worker(), self.load_timeout)
            result = None
            if values is not None or clip is not None or scan is not None:
                self._state = 'inferencing'
                # Starts AFTER the loaded acknowledgment, never at process spawn.
                result = await asyncio.wait_for(self._exchange('scan-video',scan) if scan is not None else
                                               self._exchange('infer-video-clip',clip) if clip is not None else
                                               self._exchange('infer',values), self.scan_timeout if scan is not None else self.timeout)
            self._state = 'loaded'
            return result
        except TimeoutError as error:
            LOG.error('Recognition deadline exceeded phase=%s loading_phase=%s loading_elapsed=%.3fs; terminating worker',
                      self._state, self._loading_phase, self._elapsed_loading())
            phase = 'model loading' if self._state == 'loading' else 'video scan' if scan is not None else 'inference'
            current_phase=self._loading_phase if phase=='model loading' else self._encoder['phase'] if clip is not None or scan is not None else None
            detail = ' at '+current_phase if current_phase else ''
            self._last_error = 'Recognition ' + phase + ' deadline exceeded' + detail + '; no automatic retry'
            await self._stop_worker()
            self._state = 'timed_out'
            if scan is not None:
                self._fail_scan('timeout',self._last_error)
                raise RecognitionScanError(self._scan['last_error'],504) from error
            raise RecognitionTimeout(self._last_error) from error
        except RecognitionScanError as error:
            self._last_error=error.detail['message']
            self._scan.update(state='failed',last_error=error.detail)
            await self._stop_worker()
            self._state='failed'
            raise
        except RecognitionInputError as error:
            self._last_error=str(error)
            self._state='loaded'
            raise
        except asyncio.CancelledError:
            self._last_error = 'Recognition cancelled; no automatic retry'
            await self._stop_worker()
            self._state = 'stopped' if self._closing else 'cancelled'
            if scan is not None: self._fail_scan('cancelled',self._last_error)
            if self._closing:
                raise RecognitionUnavailable('Recognition cancelled for backend shutdown') from None
            raise
        except Exception as error:
            if isinstance(error, ValueError):
                self._blocked = True  # schema/identity/protocol mismatches fail closed
            LOG.error('Recognition failed (%s): %.300s', type(error).__name__, str(error))
            self._last_error = str(error)[:500] if isinstance(error,RecognitionFailure) else 'Recognition failed; inspect server logs'
            await self._stop_worker()
            self._state = 'failed'
            if scan is not None:
                self._fail_scan('integrity_or_protocol_failure' if isinstance(error,ValueError) else 'runtime_failure',self._last_error)
                raise RecognitionScanError(self._scan['last_error']) from error
            raise RecognitionFailure(self._last_error) from error
        finally:
            self._busy = False
            self._task = None

    async def load(self):
        """Explicit opt-in warm-up only; never called by status or startup."""
        await self._operate()
        return self.status()  # snapshot after busy has been cleared

    async def infer(self, **features):
        return await self._operate(features)

    async def infer_video_clip(self, source):
        from ..schemas.video_clip import VideoClipRequest
        if set(source)!={'video_id','path','upload_root','segment_start_seconds','segment_end_seconds'}:
            raise ValueError('Invalid private uploaded-clip source binding')
        VideoClipRequest.model_validate({k:source[k] for k in ('video_id','segment_start_seconds','segment_end_seconds')})
        return await self._operate(clip=source)

    def _fail_scan(self, category, message):
        from .video_scan import failure_detail
        detail=failure_detail(self._scan['current_window'],self._scan['current_requested_segment'],category,message)
        self._scan.update(state='failed',last_error=detail)

    async def scan_video(self, source):
        from ..schemas.video_scan import VideoScanRequest
        if set(source)!={'video_id','path','upload_root','stride_seconds'}:
            raise ValueError('Invalid private uploaded-scan source binding')
        VideoScanRequest.model_validate({k:source[k] for k in ('video_id','stride_seconds')})
        return await self._operate(scan=source)

    def begin_shutdown(self):
        self._closing = True
        task = self._task
        if task is not None and not task.done():
            task.cancel()

    async def close(self):
        self.begin_shutdown()
        task = self._task
        if task is not None and task is not asyncio.current_task():
            await asyncio.wait({task}, timeout=4)
        await self._stop_worker(force=False)
        self._state = 'stopped'


_SERVICE = RecognitionService()


def get_recognition_service():
    return _SERVICE
