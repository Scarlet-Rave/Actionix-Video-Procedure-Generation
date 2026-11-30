"""Small pinned scan orchestration inventory; existing clip/head guards remain."""
import json
from pathlib import Path
from .recognition_runtime import file_sha

MANIFEST = Path(__file__).resolve().parents[2]/'CORE_VIDEO_SCAN_RUNTIME_V1.json'
MANIFEST_SHA = '24d7c97abe293fd9afa414ce27f148c0a0360e62d0a59129a84d6ce4f0ae7ba4'


class ScanRuntimeIntegrity:
    def __init__(self, project, *, manifest=MANIFEST, expected_sha=MANIFEST_SHA):
        self.project=Path(project).resolve()
        self.manifest=Path(manifest)
        self.expected_sha=expected_sha

    def verify(self):
        if self.manifest.is_symlink() or file_sha(self.manifest)!=self.expected_sha:
            raise ValueError('Video scan runtime manifest SHA mismatch')
        profile=json.loads(self.manifest.read_text())
        if profile['format']!='CORE_VIDEO_SCAN_RUNTIME_V1' or profile['window_seconds']!=2.:
            raise ValueError('Video scan runtime policy mismatch')
        for name, expected in profile['artifacts'].items():
            path=self.project/name
            if Path(name).is_absolute() or '..' in Path(name).parts or path.is_symlink() or not path.resolve().is_relative_to(self.project):
                raise ValueError('Unsafe scan runtime dependency')
            if file_sha(path)!=expected:
                raise ValueError('Scan runtime dependency SHA mismatch: '+name)
        config=json.loads((self.project/'procedural_models_core_v3/CONFIG.json').read_text())
        if config['clips']['seconds']!=2. or config['clips']['frames']!=16:
            raise ValueError('Frozen Core clip timing differs from scan policy')
        return profile

