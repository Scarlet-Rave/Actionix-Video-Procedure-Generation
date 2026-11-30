"""Small pinned encoder dependency inventory, never a historical project scan."""
from pathlib import Path
import json
from .recognition_runtime import file_sha, MANIFEST_SHA as HEAD_MANIFEST_SHA

FORMAT = 'CORE_VIDEO_CLIP_RUNTIME_V1'
MANIFEST = Path(__file__).resolve().parents[2]/'CORE_VIDEO_CLIP_RUNTIME_V1.json'
MANIFEST_SHA = '6f38636eb712fc89d8f724772cd4e70823100579bc3f3767be7115d62a9156bd'


class ClipRuntimeIntegrity:
    def __init__(self, project, *, manifest=MANIFEST, expected_sha=MANIFEST_SHA):
        self.project=Path(project).resolve(); self.manifest=Path(manifest); self.expected_sha=expected_sha

    def verify(self):
        if self.manifest.is_symlink() or file_sha(self.manifest)!=self.expected_sha:
            raise ValueError('Video clip runtime manifest SHA mismatch')
        profile=json.loads(self.manifest.read_text())
        if (profile['format']!=FORMAT or profile.get('version')!='1.0.0' or profile['recognition_runtime_manifest_sha256']!=HEAD_MANIFEST_SHA
                or profile['geometry']!=[8,14,14,384] or profile['frames']!=16 or profile['batch_size']!=1):
            raise ValueError('Video clip runtime identity/geometry differs')
        for name,expected in profile['artifacts'].items():
            path=self.project/name
            if Path(name).is_absolute() or '..' in Path(name).parts or path.is_symlink() or not path.resolve().is_relative_to(self.project):
                raise ValueError('Unsafe VideoMAE dependency path')
            if file_sha(path)!=expected: raise ValueError('VideoMAE runtime dependency SHA mismatch: '+name)
        return profile
