"""Private persistent subprocess protocol. Only this process loads Torch heads."""
from time import perf_counter
_MODULE_STARTED = perf_counter()
from contextlib import redirect_stdout
import json
import sys
from .recognition_service import FORMAT, LOCK_SHA, make_adapter, validate_features, validate_result
from .recognition_loading import LoadingTimings
_MODULE_IMPORT_SECONDS = perf_counter() - _MODULE_STARTED


def run(input_stream, output_stream, factory=None):
    adapter = None
    clip_engine = None
    def send(message):
        output_stream.write(json.dumps(message, allow_nan=False) + '\n')
        output_stream.flush()
    send({'kind': 'worker_ready', 'worker_import_seconds': _MODULE_IMPORT_SECONDS})
    try:
        for line in input_stream:
            try:
                message = json.loads(line)
                if message.get('op') == 'close':
                    break
                if message == {'op': 'load'}:
                    with redirect_stdout(sys.stderr):
                        if adapter is None:
                            send({'kind': 'phase', 'state': 'loading', 'device': None})
                            progress = LoadingTimings(send)
                            if factory is None:
                                adapter = make_adapter(progress=progress)
                            else:
                                with progress.phase('injected_model_factory'):
                                    adapter = factory()
                    # Factory only returns AFTER original frozen verification and
                    # complete construction of Verb V2 + Noun V4 + Action V3.
                    send({'kind': 'loaded', 'device': str(adapter.device), 'format': FORMAT,
                          'input_lock_sha256': LOCK_SHA})
                    continue
                if set(message)=={'op','features'} and message['op'] in ('infer-video-clip','scan-video'):
                    if adapter is None: raise ValueError('Recognition models must be loaded before clip inference')
                    with redirect_stdout(sys.stderr):
                        from .video_clip_engine import VideoClipEngine, ClipInputError
                        if clip_engine is None:
                            from .recognition_service import CORE
                            clip_engine=VideoClipEngine(CORE,adapter.device,send)
                        send({'kind':'phase','state':'inferencing','device':str(adapter.device)})
                        if message['op']=='scan-video':
                            from .video_scan import VideoScanEngine, ScanWindowError
                            try:
                                summary=VideoScanEngine(clip_engine,send).run(message['features'],adapter)
                            except ScanWindowError as error:
                                send(dict(kind='scan_error',detail=error.detail,status_code=error.status_code,
                                          integrity_failure=error.integrity_failure))
                                break  # failed scan is never silently resumed/retried
                            send(dict(kind='scan_complete',result=summary))
                            continue
                        try: result=clip_engine.run(message['features'],adapter)
                        except ClipInputError as error:
                            clip_engine.idle()
                            send({'kind':'client_error','status_code':error.status_code,'detail':str(error)})
                            continue
                    send({'kind':'result','result':result})
                    continue
                if set(message) != {'op', 'features'} or message['op'] != 'infer':
                    raise ValueError('Invalid private recognition operation')
                if adapter is None:
                    raise ValueError('Recognition models must be loaded before inference')
                # Keep import/model diagnostics off the JSON stdout channel.
                with redirect_stdout(sys.stderr):
                    import numpy as np
                    values = {k: np.asarray(v, dtype=np.float32) for k, v in message['features'].items()}
                    validate_features(values)
                    device = str(adapter.device)
                    send({'kind': 'phase', 'state': 'inferencing', 'device': device})
                    result = validate_result(adapter.predict(**values), device)
                send({'kind': 'result', 'result': result})
            except Exception as error:
                send({'kind': 'error', 'error_type': type(error).__name__,
                      'reason': str(error)[:300], 'integrity_failure': isinstance(error, ValueError)})
                break  # never retry a failed request or reuse a suspect adapter
    finally:
        with redirect_stdout(sys.stderr):
            try:
                if clip_engine is not None: clip_engine.close()
            finally:
                if adapter is not None: adapter.close()


if __name__ == '__main__':
    run(sys.stdin, sys.stdout)
