"""Uncertain local signals, not semantic labels. No hand-detection veto."""
import base64,math
from copy import deepcopy

STRONG='strong_interaction_evidence'
POSSIBLE='possible_interaction_evidence'
WEAK='weak_interaction_evidence'
INSUFFICIENT='insufficient_evidence'

def box_motion(current,previous,width,height):
    matches=[]
    for d in current:
        peers=[p for p in previous if p['phrase']==d['phrase']]
        if not peers:continue
        b=d['bbox_xyxy_pixels'];cx,cy=(b[0]+b[2])/2,(b[1]+b[3])/2
        p=min(peers,key=lambda p:math.hypot((p['bbox_xyxy_pixels'][0]+p['bbox_xyxy_pixels'][2])/2-cx,(p['bbox_xyxy_pixels'][1]+p['bbox_xyxy_pixels'][3])/2-cy))
        a=p['bbox_xyxy_pixels']
        displacement=math.hypot((cx-(a[0]+a[2])/2)/width,(cy-(a[1]+a[3])/2)/height)
        shape=max(abs((b[2]-b[0])-(a[2]-a[0]))/width,abs((b[3]-b[1])-(a[3]-a[1]))/height)
        matches.append(max(displacement,shape))
    return max(matches,default=0.),bool(matches)

def score(signals,config):
    # A static detector box alone is weak, never an interaction seed.
    if signals.get('hand_contact_and_qualified_tool'):return STRONG,4
    meaningful=signals.get('object_motion',0)>=config.object_motion_threshold or signals.get('tool_motion',0)>=config.object_motion_threshold
    local_change=signals.get('target_persistent') and signals.get('target_appearance_change',0)>=config.appearance_motion_threshold
    if signals.get('hand_target_contact') or meaningful or local_change:return POSSIBLE,2
    if signals.get('target_present') or signals.get('tool_present') or signals.get('hand_present'):return WEAK,1
    return INSUFFICIENT,0

def enrich(frames,meta,config):
    import numpy as np
    output=[];previous=None
    for original in frames:
        f=deepcopy(original);targets=f['target_detections'];tools=f['candidate_tool_detections']
        om=tm=change=0.;persistent=False
        if previous and 0<f['timestamp_seconds']-previous['timestamp_seconds']<=config.continuity_gap_seconds:
            om,persistent=box_motion(targets,previous['target_detections'],meta['width'],meta['height'])
            tm,_=box_motion(tools,previous['candidate_tool_detections'],meta['width'],meta['height'])
            x=np.frombuffer(base64.b64decode(f['appearance_grid']),dtype=np.uint8).reshape(config.appearance_grid_height,config.appearance_grid_width).astype(float)
            y=np.frombuffer(base64.b64decode(previous['appearance_grid']),dtype=np.uint8).reshape(x.shape).astype(float)
            changes=[]
            for d in targets:
                a,b,c,z=d['bbox_xyxy_pixels'];a=max(0,min(x.shape[1]-1,int(a/meta['width']*x.shape[1])));c=max(a+1,min(x.shape[1],math.ceil(c/meta['width']*x.shape[1])))
                b=max(0,min(x.shape[0]-1,int(b/meta['height']*x.shape[0])));z=max(b+1,min(x.shape[0],math.ceil(z/meta['height']*x.shape[0])))
                changes.append(float(np.abs(x[b:z,a:c]-y[b:z,a:c]).mean()/255))
            change=max(changes,default=0.)
        old=f['evidence_signals']
        s=dict(hand_present=bool(f['hands']),target_present=bool(targets),tool_present=bool(tools),
            hand_target_contact=old.get('hand_target_spatially_close',False),hand_contact_and_qualified_tool=bool(old.get('qualifying_tool_target_detection_ids')) and old.get('hand_target_spatially_close',False),
            object_motion=om,tool_motion=tm,target_persistent=persistent,target_appearance_change=change)
        f['evidence_state'],f['evidence_score']=score(s,config)
        f['multi_signal_evidence']=s
        f['identity_status']='unresolved; generic detector candidates, not confirmed identities'
        output.append(f);previous=original
    return output

def continuous(a,b):
    # Matching candidate label is insufficient; require spatial continuity too.
    for x in a['target_detections']:
        for y in b['target_detections']:
            if x['phrase']!=y['phrase']:continue
            p=x['bbox_xyxy_pixels'];q=y['bbox_xyxy_pixels']
            intersection=max(0,min(p[2],q[2])-max(p[0],q[0]))*max(0,min(p[3],q[3])-max(p[1],q[1]))
            union=(p[2]-p[0])*(p[3]-p[1])+(q[2]-q[0])*(q[3]-q[1])-intersection
            if union>0 and intersection/union>=.2:return True
    return False

def temporal_regions(frames,fps,gap_seconds=.5):
    from .sampled_temporal import temporal_regions as baseline
    # Positive seeds only. Bridge a bounded gap if both ends support the same
    # spatial target. No weak-only stretch becomes a new interaction region.
    rows=deepcopy(frames);seeds=[i for i,f in enumerate(rows) if f['evidence_state'] in (STRONG,POSSIBLE)]
    for f in rows:
        if f['evidence_state']==WEAK:f['evidence_state']=INSUFFICIENT
    gaps=[]
    for a,b in zip(seeds,seeds[1:]):
        if b>a+1 and rows[b]['timestamp_seconds']-rows[a]['timestamp_seconds']<=gap_seconds and continuous(rows[a],rows[b]):
            for i in range(a+1,b):rows[i]['evidence_state']=POSSIBLE
            gaps.append(dict(start_time=rows[a]['timestamp_seconds'],end_time=rows[b]['timestamp_seconds'],missing_selected_frames=b-a-1,reason='bounded_same_target_continuity'))
    # No second unconditional gap merge; continuity was checked explicitly.
    # A long unobserved interval must split even if its endpoints happen to be
    # adjacent in the sparse selected-frame list.
    partitions=[];part=[]
    for f in rows:
        if part and f['timestamp_seconds']-part[-1]['timestamp_seconds']>gap_seconds:
            partitions.append(part);part=[]
        part.append(f)
    if part:partitions.append(part)
    raw=[];merged=[]
    for part in partitions:
        a,b=baseline(part,fps,gap_seconds=0);raw.extend(a);merged.extend(b)
    for i,r in enumerate(raw,1):r['region_number']=i
    for i,r in enumerate(merged,1):r['region_number']=i
    for region in merged:
        region['observation_gaps']=[g for g in gaps if region['start_time']<=g['start_time'] and g['end_time']<=region['end_time']]
        # Keep original measurements: bridge rows are not invented detections.
        actual=[f for f in frames if region['start_frame']<=f['frame_number']<=region['end_frame']]
        region['observed_regions']=[dict(start_frame=f['frame_number'],end_frame=f['frame_number'],start_time=f['timestamp_seconds'],end_time=f['timestamp_seconds']+1/fps) for f in actual if f['evidence_state'] in (STRONG,POSSIBLE)]
    return raw,merged
