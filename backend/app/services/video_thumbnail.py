"""Bounded, presentation-timestamp-checked thumbnails for uploaded videos."""
from concurrent.futures import Future, TimeoutError
from functools import lru_cache
from fractions import Fraction
from io import BytesIO
from threading import Lock
from time import monotonic

from .video_clip_engine import fingerprint

MAX_SIDE = 480
MAX_SOURCE_PIXELS = 4096 * 4096
MAX_PACKETS = 360
MAX_SECONDS = 3
MAX_CONCURRENT = 2
DEMUXERS = {'.mp4': 'mov', '.m4v': 'mov', '.mov': 'mov',
            '.mkv': 'matroska', '.webm': 'matroska', '.avi': 'avi'}


class ThumbnailUnavailable(Exception):
    pass


class ThumbnailBusy(Exception):
    pass


@lru_cache(maxsize=128)
def extract(video_id, path, version, start, end):
    import av

    demuxer = DEMUXERS.get(path.suffix.lower())
    if demuxer is None:
        raise ThumbnailUnavailable()
    lower, upper = Fraction(str(start)), Fraction(str(end))
    deadline = monotonic() + MAX_SECONDS
    try:
        # Read the resolved upload directly and disallow nested URLs or external files.
        with path.open('rb') as source, av.open(
            source, format=demuxer, options={'protocol_whitelist': 'none'},
            timeout=(MAX_SECONDS, MAX_SECONDS),
        ) as container:
            stream = next(iter(container.streams.video), None)
            if stream is None or not stream.time_base:
                raise ThumbnailUnavailable()
            codec = stream.codec_context
            if not (0 < codec.width * codec.height <= MAX_SOURCE_PIXELS):
                raise ThumbnailUnavailable()
            if stream.duration is not None and lower >= stream.duration * stream.time_base:
                raise ThumbnailUnavailable()
            codec.thread_count = 1
            origin = stream.start_time or 0
            if lower:
                container.seek(int(lower / stream.time_base) + origin, stream=stream, backward=True)
            for number, packet in enumerate(container.demux(stream)):
                if number >= MAX_PACKETS or monotonic() >= deadline:
                    break
                for frame in packet.decode():
                    if monotonic() >= deadline:
                        raise ThumbnailUnavailable()
                    if frame.pts is None or not frame.time_base:
                        continue
                    timestamp = frame.pts * frame.time_base - origin * stream.time_base
                    if timestamp >= upper:
                        raise ThumbnailUnavailable()
                    if timestamp < lower:
                        continue
                    if not (0 < frame.width * frame.height <= MAX_SOURCE_PIXELS):
                        raise ThumbnailUnavailable()
                    scale = min(1, MAX_SIDE / max(frame.width, frame.height))
                    image = frame.reformat(width=max(1, round(frame.width * scale)),
                                           height=max(1, round(frame.height * scale)), format='rgb24').to_image()
                    output = BytesIO()
                    image.save(output, 'JPEG', quality=78)
                    if fingerprint(path) != version:
                        raise ThumbnailUnavailable()
                    return output.getvalue(), float(timestamp)
    except (av.FFmpegError, OSError, ValueError, OverflowError) as error:
        raise ThumbnailUnavailable() from error
    raise ThumbnailUnavailable()


_lock = Lock()
_active = {}


def thumbnail(video_id, path, start, end):
    try:
        key = (video_id, path, fingerprint(path), start, end)
    except OSError as error:
        raise ThumbnailUnavailable() from error

    with _lock:
        future = _active.get(key)
        leader = future is None
        if leader:
            if len(_active) >= MAX_CONCURRENT:
                raise ThumbnailBusy()
            future = _active[key] = Future()
    if not leader:
        try:
            return future.result(timeout=MAX_SECONDS + 2)
        except TimeoutError as error:
            raise ThumbnailBusy() from error
    try:
        result = extract(*key)
    except Exception as error:
        future.set_exception(error)
        raise
    else:
        future.set_result(result)
        return result
    finally:
        with _lock:
            del _active[key]
