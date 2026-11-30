"""Ephemeral request-owned reporting; no model, result or runtime-lock changes."""
from copy import deepcopy


class DraftProgress:
    def __init__(self, request_id, video_id, recognition):
        self.request_id, self.video_id = str(request_id), str(video_id)
        self.recognition = recognition
        self.state, self.phase = 'processing', 'preparing'
        self.windows = self.completed = self.milestones = self.percent = 0
        self.scanning = False

    def capture_scan(self):
        if not self.scanning or self.state != 'processing':
            return
        try:
            status = self.recognition.status()
            if hasattr(status, 'model_dump'):
                status = status.model_dump()
        except Exception:
            return  # telemetry failure must never change processing results
        if not isinstance(status, dict) or status.get('busy') is not True:
            return
        self.phase = 'preparing' if status.get('state') == 'loading' else 'recognition'
        scan = status.get('scan', {})
        if not isinstance(scan, dict) or scan.get('video_id') != self.video_id or scan.get('state') != 'running':
            return
        total, done = scan.get('total_windows'), scan.get('completed_windows')
        if type(total) is int and type(done) is int and 0 < total <= 10000 and 0 <= done <= total:
            if self.windows in (0, total):
                self.windows = total
                self.completed = max(self.completed, done)

    def scan_finished(self, raw):
        total = raw.get('scan_policy', {}).get('window_count') if isinstance(raw, dict) else None
        if type(total) is int and 0 < total <= 10000:
            self.windows = self.completed = total
        self.phase = 'organizing'

    def advance(self, milestones, phase):
        self.milestones = max(self.milestones, milestones)
        self.phase = phase

    def finish(self, success=False, cancelled=False):
        self.snapshot()  # retain the most recent confirmed counts on failure/cancel
        self.scanning = False
        self.state = 'completed' if success else 'cancelled' if cancelled else 'failed'
        self.phase = self.state
        if success:
            self.milestones, self.percent = 3, 100

    def snapshot(self):
        self.capture_scan()
        total = self.windows + 3 if self.windows else None
        done = self.completed + self.milestones
        if total and self.state == 'processing':
            self.percent = max(self.percent, min(99, 100 * done // total))
        return deepcopy(dict(request_id=self.request_id, video_id=self.video_id, state=self.state,
            phase=self.phase, completed_windows=self.completed, total_windows=self.windows,
            completed_units=done, total_units=total, progress_percent=self.percent,
            progress_basis='completed_work_units_not_elapsed_time'))


class ProgressRecognition:
    """Observe the existing admitted scan without changing arguments or output.

    A scan coroutine admits/resets its status before its first await. Since this
    wrapper runs on that same event loop, another request cannot interleave in
    that synchronous admission section. Already-busy scans are never observed.
    """
    def __init__(self, recognition, progress):
        self.recognition, self.progress = recognition, progress

    async def scan_video(self, source):
        try:
            status = self.recognition.status()
            if hasattr(status, 'model_dump'):
                status = status.model_dump()
        except Exception:
            status = {}
        if isinstance(status, dict) and status.get('busy') is True:
            return await self.recognition.scan_video(source)  # existing busy rejection
        self.progress.phase, self.progress.scanning = 'recognition', True
        try:
            raw = await self.recognition.scan_video(source)
        finally:
            self.progress.capture_scan()
            self.progress.scanning = False
        self.progress.scan_finished(raw)
        return raw
