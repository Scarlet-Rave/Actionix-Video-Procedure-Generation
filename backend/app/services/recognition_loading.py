"""Runtime loading telemetry; historical traversal helper is offline-only."""
from contextlib import contextmanager, ExitStack
from functools import wraps
import os
from pathlib import Path
import sys
from time import perf_counter


class LoadingTimings:
    def __init__(self, emit, clock=perf_counter):
        self.emit = emit
        self.clock = clock
        self.started = clock()
        self.stack = []
        self.timings = {}

    def record(self, name, seconds):
        value = self.timings.setdefault(name, {'calls': 0, 'total_seconds': 0., 'max_seconds': 0.})
        value['calls'] += 1
        value['total_seconds'] += max(0., seconds)
        value['max_seconds'] = max(value['max_seconds'], max(0., seconds))

    def publish(self):
        now = self.clock()
        name, start = self.stack[-1] if self.stack else ('loading_finalization', now)
        self.emit({'kind': 'loading_progress', 'phase': name,
                   'elapsed_seconds': max(0., now - self.started),
                   'phase_elapsed_seconds': max(0., now - start),
                   'timings': {k: dict(v) for k, v in self.timings.items()}})

    @contextmanager
    def phase(self, name):
        start = self.clock()
        self.stack.append((name, start))
        self.publish()
        try:
            yield
        finally:
            self.record(name, self.clock() - start)
            self.stack.pop()
            self.publish()


def protected_snapshot(module, lock, readers=(), resolve=None):
    """Same V4 digest/checks, indexed owning handles, no per-payload resolve.

    This deliberately retains physical SHA reads of EVERY file on EVERY pass,
    the modern locks, legacy inventory equality and before/after comparisons.
    No mtime/size memoization, manifest-only shortcut, or cached byte hash.
    """
    resolve = resolve or (lambda path: path.resolve())
    lookup = {}
    for reader in readers:
        lookup.setdefault(reader[0], reader)  # preserve original first-match rule
    files = {}; directories = {}
    roots = [(name, module.ROOT / name) for name in module.PROTECTED_DIRS]
    roots += [('project/' + p.name, p) for p in sorted(module.ROOT.parent.glob('procedural_models_dev2*'))]
    roots += [('active_backend', module.ROOT.parent / 'backend/app')]
    for name, root in roots:
        if root.is_symlink() or not root.is_dir():
            raise ValueError('Missing/unsafe protected directory: ' + name)
        directories[name] = True
        legacy = module.CACHE_PROTECTION.get(name) == 'historical_frozen_inventory'
        actual = {}
        for path in sorted(root.rglob('*')):
            if '__pycache__' in path.parts and not legacy: continue
            if path.is_symlink(): raise ValueError('Protected symlink rejected: ' + str(path))
            if path.is_file():
                # Canonicalization in the frozen loop only selected an owning
                # handle; it was not an extra content-integrity assertion.
                # Ordinary payloads can be SHA-read directly. Native Windows
                # sharing violations for an alias of a locked file fall back to
                # canonical lookup and the ORIGINAL owning-handle hash routine.
                reader = lookup.get(path)
                relative = path.relative_to(root).as_posix()
                size = path.stat().st_size
                try:
                    value = module.protected_sha(path, reader)
                except OSError as error:
                    if not lookup or not (isinstance(error, PermissionError) or getattr(error, 'winerror', None) in (32, 33)):
                        raise
                    reader = lookup.get(resolve(path))
                    if reader is None: raise
                    value = module.protected_sha(path, reader)
                actual[relative] = [size, value]
                files[name + '/' + relative] = actual[relative]
        if legacy and actual != module.legacy_inventory(lock, name):
            raise ValueError('Legacy frozen cache inventory/hash mismatch: ' + name)
    for name in lock['source_files_sha256']:
        files['core/' + name] = [(module.ROOT / name).stat().st_size, module.sha(module.ROOT / name)]
    env = module.ROOT.parent / 'backend/.env'
    files['active_environment'] = [env.stat().st_size, module.sha(env)] if env.exists() else None
    return dict(sha256=module.digest(dict(files=files, directories=directories)))


@contextmanager
def replace(obj, name, value):
    previous = getattr(obj, name)
    setattr(obj, name, value)
    try: yield
    finally: setattr(obj, name, previous)


@contextmanager
def instrument_frozen_loading(adapter, progress):
    """Observe unchanged constructor operations; restore every wrapper on exit."""
    def timed(fn, name):
        @wraps(fn)
        def call(*args, **kwargs):
            with progress.phase(name): return fn(*args, **kwargs)
        return call

    with ExitStack() as stack:
        for name, phase in (('load_bundle', 'input_bundle_verification'),
                            ('validate_lock', 'runtime_integrity_verification'),
                            ('validate_selected', 'selected_checkpoint_identity_verification'),
                            ('read_taxonomy', 'class_map_taxonomy_verification'),
                            ('candidate_mapping', 'class_map_taxonomy_verification'),
                            ('choose_device', 'device_selection')):
            stack.enter_context(replace(adapter, name, timed(getattr(adapter, name), phase)))

        # Only selected checkpoint hashes and small identity headers emit events.
        # All other SHA calls still execute normally; no per-file console flood.
        import integrity
        original_sha, original_read = integrity.sha, integrity.read
        def key(path): return os.path.normcase(os.path.abspath(os.fspath(path)))
        checkpoints = {key(adapter.ROOT / item[1]): kind for kind, item in adapter.SPECS.items()}
        def hash_file(path):
            kind = checkpoints.get(key(path))
            if kind:
                with progress.phase(kind + '_checkpoint_hash_verification'): return original_sha(path)
            if Path(path).name in ('FULL_PLAN.json', 'PLAN.json', 'MANIFEST.json', 'MANIFEST.sha256.json',
                                   'TEMPORAL_FULL_MANIFEST.json', 'TEMPORAL_FULL_PLAN.json',
                                   'TEMPORAL_FULL_MANIFEST.sha256.json'):
                with progress.phase('feature_cache_identity_verification'): return original_sha(path)
            return original_sha(path)
        def read_file(path):
            phase = 'input_lock_loading' if Path(path).name == adapter.LOCK_FILE else (
                'class_map_taxonomy_verification' if Path(path).name == 'FROZEN_HEADS_CLASS_MAP.json' else None)
            if phase:
                with progress.phase(phase): return original_read(path)
            return original_read(path)
        for module in list(sys.modules.values()):
            filename = getattr(module, '__file__', None)
            if not isinstance(filename, (str, os.PathLike)) or Path(filename).parent != adapter.ROOT: continue
            if getattr(module, 'sha', None) is original_sha:
                stack.enter_context(replace(module, 'sha', hash_file))
            if getattr(module, 'read', None) is original_read:
                stack.enter_context(replace(module, 'read', read_file))

        selected_models = {}
        original_head = adapter.load_head
        def head(selected, kind, mapping):
            with progress.phase(kind + '_model_loading'):
                model = original_head(selected, kind, mapping)
            selected_models[id(model)] = kind
            return model
        stack.enter_context(replace(adapter, 'load_head', head))
        torch = adapter.torch
        original_load = torch.load
        def deserialize(path, *args, **kwargs):
            kind = checkpoints.get(key(path)) if isinstance(path, (str, os.PathLike)) else None
            if kind:
                with progress.phase(kind + '_checkpoint_deserialization'):
                    return original_load(path, *args, **kwargs)
            return original_load(path, *args, **kwargs)
        stack.enter_context(replace(torch, 'load', deserialize))
        original_to = torch.nn.Module.to
        def transfer(model, *args, **kwargs):
            kind = selected_models.get(id(model))
            if kind:
                device = args[0] if args else kwargs.get('device')
                phase = 'cuda_transfer' if str(device).startswith('cuda') else 'cpu_transfer'
                with progress.phase(phase), progress.phase(kind + '_device_transfer'):
                    return original_to(model, *args, **kwargs)
            return original_to(model, *args, **kwargs)
        stack.enter_context(replace(torch.nn.Module, 'to', transfer))
        # Observe the actual lazy initializer called by Module.to; never invoke
        # it ourselves and never allocate a profiling tensor/CUDA event.
        if hasattr(torch.cuda, '_lazy_init'):
            stack.enter_context(replace(torch.cuda, '_lazy_init', timed(torch.cuda._lazy_init, 'cuda_initialization')))
        yield
