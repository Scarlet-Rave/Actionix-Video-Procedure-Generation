"""Pinned inference dependencies, distinct from the explicit historical audit."""
from contextlib import contextmanager, ExitStack, nullcontext
from copy import deepcopy
import hashlib
import json
from pathlib import Path, PureWindowsPath
from .recognition_loading import replace

PROFILE = 'CORE_BEST_HEAD_RUNTIME_INTEGRITY_V1'
MANIFEST = Path(__file__).resolve().parents[2] / 'CORE_BEST_HEAD_RUNTIME_V1.json'
MANIFEST_SHA = 'f5f4be77f146d11b84030deeb49c93db62be35b776acf29e31f557872ef07fc8'


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def file_sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''): value.update(block)
    return value.hexdigest()


class RuntimeIntegrity:
    def __init__(self, root, inference_lock_sha, *, manifest=MANIFEST, manifest_sha=MANIFEST_SHA, progress=None):
        self.root = Path(root).resolve()
        self.manifest_path = Path(manifest)
        self.manifest_sha = manifest_sha
        self.inference_lock_sha = inference_lock_sha
        self.progress = progress
        self.profile = None
        self.lock = None

    def phase(self, name):
        return self.progress.phase(name) if self.progress is not None else nullcontext()

    def checkpoint_path(self, stored, selected):
        """Map only the exact pinned Core suffix; never use an old/external file."""
        relative = Path(selected['checkpoint'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Unsafe selected checkpoint path')
        path = self.root / relative
        old = PureWindowsPath(str(stored))
        suffix = (self.root.name, *relative.parts)
        if (not old.is_absolute() or '..' in old.parts
                or tuple(p.casefold() for p in old.parts[-len(suffix):]) !=
                   tuple(p.casefold() for p in suffix)
                or path.is_symlink() or not path.resolve().is_relative_to(self.root)):
            raise ValueError('Runtime selected checkpoint path differs')
        return path

    def relocated_selection(self, selected):
        """A disposable path-only view; frozen identities and lock stay intact."""
        if self.profile is None or selected != self.lock['selected_heads']:
            raise ValueError('Runtime selected checkpoint identity differs')
        relocated = deepcopy(selected)
        for kind, item in relocated.items():
            item['checkpoint'] = str(self.checkpoint_path(item['checkpoint'], self.profile['selected_heads'][kind]))
        return relocated

    def verify(self):
        """Only an explicit finite file inventory: no glob, rglob, walk or caches."""
        with self.phase('runtime_integrity_verification'):
            if self.manifest_path.is_symlink() or file_sha(self.manifest_path) != self.manifest_sha:
                raise ValueError('Runtime integrity manifest SHA mismatch')
            profile = json.loads(self.manifest_path.read_text(encoding='utf-8-sig'))
            if (profile.get('format') != PROFILE or profile.get('version') != '1.0.0'
                    or profile.get('inference_lock_sha256') != self.inference_lock_sha
                    or profile.get('scope') != 'runtime_dependencies_only'):
                raise ValueError('Runtime integrity profile identity mismatch')
            artifacts = profile.get('artifacts')
            if not isinstance(artifacts, dict) or not artifacts:
                raise ValueError('Runtime dependency inventory missing')
            required = {'BEST_HEAD_INFERENCE_V1_LOCK.json', 'best_head_inference.py',
                        'FROZEN_HEADS_CLASS_MAP.json', 'soft_probability_fusion.py',
                        'data/fine-grained-annotations/actions.csv'}
            if not required.issubset(artifacts): raise ValueError('Required runtime identity absent')
            observed = {}
            for name in sorted(artifacts):
                spec = artifacts[name]
                relative = Path(name)
                path = self.root / relative
                if relative.is_absolute() or '..' in relative.parts or path.is_symlink() or not path.resolve().is_relative_to(self.root):
                    raise ValueError('Unsafe runtime dependency path: ' + name)
                role = spec['role']
                phase = spec.get('head', '') + '_checkpoint_hash_verification' if role == 'checkpoint' else (
                    'feature_cache_identity_verification' if role == 'cache_identity' else None)
                with self.phase(phase) if phase else nullcontext():
                    observed[name] = file_sha(path)
                if observed[name] != spec['sha256']:
                    raise ValueError('Runtime dependency SHA mismatch: ' + name)
            lock = json.loads((self.root/'BEST_HEAD_INFERENCE_V1_LOCK.json').read_text(encoding='utf-8-sig'))
            if (observed['BEST_HEAD_INFERENCE_V1_LOCK.json'] != self.inference_lock_sha
                    or lock.get('format') != 'CORE_BEST_HEAD_INFERENCE_V1' or lock.get('active') is not False
                    or lock.get('eps') != 1e-12 or lock.get('weights') != {'action': 1., 'verb': 1., 'noun': 1.}
                    or hashlib.sha256(canonical({k:v for k,v in lock.items() if k!='lock_sha256'})).hexdigest() != lock.get('lock_sha256')):
                raise ValueError('Frozen inference/fusion lock identity mismatch')
            for kind, selected in profile['selected_heads'].items():
                item = lock['selected_heads'][kind]
                if ({k: item[k] for k in ('version','selected_epoch','checkpoint_sha256')} !=
                        {k: selected[k] for k in ('version','selected_epoch','checkpoint_sha256')}
                        or self.checkpoint_path(item['checkpoint'], selected).resolve() != (self.root/selected['checkpoint']).resolve()
                        or artifacts[selected['checkpoint']]['sha256'] != selected['checkpoint_sha256']):
                    raise ValueError('Runtime selected checkpoint identity differs: ' + kind)
            if set(profile['selected_heads']) != {'verb','noun','action'}:
                raise ValueError('Exactly three frozen runtime checkpoints required')
            if profile['feature_cache_identities'] != lock['feature_cache_identities']:
                raise ValueError('Runtime reference feature representations differ')
            self.profile, self.lock = profile, lock
            return {'scope': 'runtime_dependencies_only', 'format': PROFILE,
                    'manifest_sha256': self.manifest_sha, 'artifact_count': len(observed),
                    'dependencies_sha256': hashlib.sha256(canonical(observed)).hexdigest(),
                    'historical_artifacts_verified': False}

    def check_lock(self, adapter, lock):
        proof = self.verify()
        if lock != self.lock or adapter.EPS != 1e-12 or adapter.WEIGHTS != {'action':1.,'verb':1.,'noun':1.} or adapter.COVERAGE != lock['coverage']:
            raise ValueError('Runtime adapter/fusion/coverage differs from frozen lock')
        # Original selection-history/epoch/run proofs are small, explicitly
        # pinned dependencies. No training data or historical tree is visited.
        adapter.validate_selected(self.relocated_selection(lock['selected_heads']))
        return proof

    @contextmanager
    def guard(self, adapter, lock):
        before = self.check_lock(adapter, lock)
        try: yield before
        finally:
            after = self.check_lock(adapter, lock)
            if before != after: raise ValueError('Runtime inference dependencies changed during operation')

    @contextmanager
    def online_scope(self, adapter):
        """Use the original models/fusion with a real runtime dependency guard.

        Scoped only to this serial, isolated worker. The original historical
        guards restore afterwards and remain available to the offline CLI.
        """
        with ExitStack() as stack:
            original_load_head = adapter.load_head
            def load_head(selected, kind, mapping):
                # Keep the original checkpoint loader, payload checks and epoch check.
                # Only its filesystem argument changes, after the full pinned guard.
                self.check_lock(adapter, self.lock)
                if selected != self.lock['selected_heads'][kind]:
                    raise ValueError('Runtime selected checkpoint identity differs: ' + kind)
                relocated = self.relocated_selection(self.lock['selected_heads'])
                return original_load_head(relocated[kind], kind, mapping)
            stack.enter_context(replace(adapter, 'validate_lock', lambda lock: self.check_lock(adapter, lock)))
            stack.enter_context(replace(adapter, 'protected_inputs', lambda lock: self.guard(adapter, lock)))
            stack.enter_context(replace(adapter, 'load_head', load_head))
            yield


class RuntimeAdapter:
    def __init__(self, adapter, module, integrity):
        self.adapter, self.module, self.integrity = adapter, module, integrity

    @property
    def device(self): return self.adapter.device

    def predict(self, **features):
        with self.integrity.online_scope(self.module):
            result = self.adapter.predict(**features)
        # Original result's historical flags must not imply a full-project audit.
        result['integrity'].update(protected_artifacts_before_after_verified=False,
            runtime_dependencies_before_after_verified=True, historical_artifacts_verified=False,
            runtime_integrity_profile=PROFILE, runtime_integrity_manifest_sha256=self.integrity.manifest_sha)
        result['model_identity']['runtime_integrity_profile'] = PROFILE
        result['model_identity']['runtime_integrity_manifest_sha256'] = self.integrity.manifest_sha
        return result

    def close(self): self.adapter.close()
