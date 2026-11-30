"""Track only models used by this assistant; release never loads or touches another model."""
from threading import Lock

_guard = Lock()
_owned = set()


def remember(model):
    with _guard: _owned.add(model)


def owned():
    with _guard: return tuple(sorted(_owned))


def forget(model):
    with _guard: _owned.discard(model)
