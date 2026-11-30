"""Notify recognition before Uvicorn waits for active ASGI requests to finish."""
from contextlib import contextmanager
import signal
import threading


@contextmanager
def shutdown_notification(service):
    # Chain, never replace, the server's existing signal behavior. TestClient
    # runs lifespan in a background thread and must not install signal handlers.
    installed = {}
    if threading.current_thread() is threading.main_thread():
        signals = [signal.SIGINT, signal.SIGTERM]
        if hasattr(signal, 'SIGBREAK'):
            signals.append(signal.SIGBREAK)
        for signum in signals:
            previous = signal.getsignal(signum)
            if not callable(previous):
                continue
            def notify(sig, frame, prior=previous):
                service.begin_shutdown()  # flag/cancel only, no I/O in the handler
                return prior(sig, frame)
            signal.signal(signum, notify)
            installed[signum] = (previous, notify)
    try:
        yield
    finally:
        for signum, (previous, handler) in installed.items():
            if signal.getsignal(signum) is handler:
                signal.signal(signum, previous)
