from pathlib import Path, PurePosixPath, PureWindowsPath
from uuid import uuid4

ALLOWED_EXTENSIONS = {'.mp4', '.mov', '.mkv', '.avi', '.webm', '.m4v'}


def upload_names(original: str | None):
    if not original or '\x00' in original:
        raise ValueError('Missing or invalid filename')
    # Both Windows and POSIX client path separators are stripped. Only the
    # UUID filename is used for disk storage; original basename is metadata.
    name = PurePosixPath(PureWindowsPath(original).name).name
    if not name or len(name) > 255:
        raise ValueError('Invalid filename')
    extension = Path(name).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError('Unsupported video format')
    return name, f'{uuid4()}{extension}'


def save_upload(stream, directory: Path, stored_name: str, limit: int) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    root = directory.resolve()
    final = (root / stored_name).resolve()
    if final.parent != root:
        raise ValueError('Invalid storage path')
    total = 0
    created = False
    try:
        # Exclusive creation avoids overwriting collisions. No API/database
        # record exposes this file until the complete upload has succeeded.
        with final.open('xb') as output:
            created = True
            while chunk := stream.read(1024 * 1024):
                total += len(chunk)
                if total > limit:
                    raise ValueError('Video exceeds upload size limit')
                output.write(chunk)
        if total == 0:
            raise ValueError('Uploaded video is empty')
        return final
    except Exception:
        if created:
            final.unlink(missing_ok=True)
        raise
