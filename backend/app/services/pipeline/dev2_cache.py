"""Job/source/config-bound immutable frame results, independent of chunk order."""
from pathlib import Path
import json,os,uuid
from .unit_store import digest
from .common import read,PipelineError

def filesystem_path(path):
    """Use Win32 extended-length paths without changing cache identity/layout."""
    path=Path(path)
    if os.name!='nt':return path
    value=os.path.abspath(str(path))
    if value.startswith('\\\\?\\'):return Path(value)
    return Path('\\\\?\\UNC\\'+value[2:] if value.startswith('\\\\') else '\\\\?\\'+value)

def atomic(path,value):
    """Same strict JSON/fsync/replace semantics; long temporary names are safe."""
    path=filesystem_path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        with temp.open('w',encoding='utf-8') as stream:
            json.dump(value,stream,ensure_ascii=False,allow_nan=False,indent=2)
            stream.flush();os.fsync(stream.fileno())
        os.replace(temp,path)
    finally:
        if temp.exists():temp.unlink()

class FrameCache:
    def __init__(self,root,identity):
        self.root=Path(root)/'units/frame_cache'/identity;self.identity=identity
        self.hits=0;self.misses=0
    def get(self,selection):
        p=filesystem_path(self.root/(str(selection['frame_number'])+'.json'))
        if not p.exists():self.misses+=1;return None
        x=read(p)
        if x.get('identity')!=self.identity or x.get('selection')!=selection or digest(x['payload'])!=x.get('payload_hash'):
            raise PipelineError('DEV-2 frame cache identity/source/payload mismatch; reuse refused')
        self.hits+=1;return x['payload']
    def put(self,selection,payload):
        if payload['frame_number']!=selection['frame_number'] or payload['timestamp_seconds']!=selection['timestamp_seconds'] or payload['selection']!=selection:
            raise PipelineError('DEV-2 cached frame source ownership differs')
        p=filesystem_path(self.root/(str(selection['frame_number'])+'.json'))
        if p.exists():
            if self.get(selection)!=payload:raise PipelineError('DEV-2 refusing to overwrite existing frame evidence')
            return
        atomic(p,dict(identity=self.identity,selection=selection,payload=payload,payload_hash=digest(payload)))

def image_landmarker():
    # IMAGE mode makes one selected-frame result independent of prior chunk
    # tracking history. Required for safe overlap/resume reuse.
    import mediapipe as mp
    from .common import PROJECT
    marker=mp.tasks.vision.HandLandmarker.create_from_options(mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(PROJECT/'models/mediapipe/hand_landmarker.task')),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,num_hands=2,
        min_hand_detection_confidence=.5,min_hand_presence_confidence=.5,min_tracking_confidence=.5))
    class Adapter:
        def __enter__(self):return self
        def __exit__(self,*args):marker.close()
        def detect_for_video(self,image,timestamp):return marker.detect(image)
    return Adapter()

