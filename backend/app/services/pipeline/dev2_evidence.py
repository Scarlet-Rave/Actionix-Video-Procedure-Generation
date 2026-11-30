"""Decoded-time keyframes only; deterministic bounded existing-frame fallback."""
import hashlib,json
from pathlib import Path
from .common import PipelineError
from . import gemini_generation as baseline

ordered=baseline.ordered
validate_output=baseline.validate_output
assemble=baseline.assemble
usage_summary=baseline.usage_summary

def authoritative_visual_timestamps(visual,timeline):
    indices=visual['representative_frames']
    if any(type(i) is not int or not 0<=i<len(timeline) for i in indices):
        raise PipelineError('DEV-2 representative source frame outside decoded timeline')
    visual['derived_fps_timestamps_seconds']=visual['representative_timestamps_seconds']
    visual['representative_timestamps_seconds']=[timeline[i]['timestamp_seconds'] for i in indices]
    visual['timestamp_source']='decoded_presentation_timestamp'
    visual['frame_records']=[dict(frame_index=i,decoded_timestamp=timeline[i]['timestamp_seconds']) for i in indices]

def compact_evidence(segment,source,config):
    evidence=baseline.compact_evidence(segment,source,config)
    rows=[f.get('multi_signal_evidence',{}) for f in source['per_frame_results'] if segment['start_frame']<=f['frame_number']<=segment['end_frame']]
    evidence['motion'].update({k:max((f.get(k,0.) for f in rows),default=0.) for k in ('object_motion','tool_motion','target_appearance_change')})
    evidence['motion']['signals_are_candidate_changes_not_action_identity']=True
    return evidence

def keyframes(segment,config):
    visual=segment['visual_evidence'];paths=visual['image_paths'];times=visual['representative_timestamps_seconds']
    if len(paths)!=len(times):raise PipelineError('DEV-2 keyframe paths/timestamps differ')
    pool=list(zip(paths,times))
    a,b=segment['start_time_seconds'],segment['end_time_seconds']
    eligible=[(Path(p),t) for p,t in pool if a<=t<=b and Path(p).is_file()]
    fallback=None
    if not eligible:
        # Parent membership is explicit; do not search arbitrary job images.
        pool=visual.get('parent_region_keyframes',[])
        parent=segment.get('parent_hoi_region_id')
        candidates=[]
        for row in pool:
            p=Path(row['path']);t=row['decoded_timestamp']
            distance=max(a-t,t-b,0.)
            if row['parent_region_id']==parent and p.is_file() and distance<=config.keyframe_tolerance_seconds:
                candidates.append((distance,t,str(p),p))
        if candidates:
            distance,t,_,p=min(candidates);eligible=[(p,t)]
            fallback=dict(used=True,reason='decoded_timestamp_boundary_drift',distance_seconds=distance,
                decoded_timestamp=t,parent_region_id=parent,path=str(p))
        else:raise PipelineError('DEV-2 no eligible existing parent-region keyframe within timestamp tolerance; no unrelated decoding fallback')
    unique=[];seen=set()
    for p,t in sorted(eligible,key=lambda x:(x[1],str(x[0]))):
        h=hashlib.sha256(p.read_bytes()).hexdigest()
        if h not in seen:unique.append((p,t));seen.add(h)
    chosen=[unique[0]]
    if len(unique)>1 and config.keyframes_per_segment==2:chosen.append(unique[-1])
    segment['keyframe_selection']=fallback or dict(used=False,distance_seconds=0.,timestamp_source='decoded_presentation_timestamp')
    return [p for p,t in chosen],[t for p,t in chosen]

def evidence_for(segment,source,config,workspace):
    evidence=compact_evidence(segment,source,config);images,times=keyframes(segment,config)
    if any(not p.resolve().is_relative_to(Path(workspace).resolve()) for p in images):
        raise PipelineError('Keyframe evidence must be inside this job workspace')
    evidence['key_frame_timestamps']=times
    serialized=json.dumps(evidence,separators=(',',':'),allow_nan=False)
    if len(serialized.encode())>config.max_evidence_bytes:raise PipelineError('Compact evidence exceeds configured byte budget')
    return evidence,images,serialized

