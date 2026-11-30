"""Sparse source-time adapters; no detector output is invented for skipped frames."""
from copy import deepcopy


def temporal_regions(frames, fps, gap_seconds=.2):
    by_index={f['frame_number']:f for f in frames}
    groups=[];active=[]
    for f in frames:
        if f['evidence_state']!='insufficient_evidence':active.append(f)
        elif active:groups.append(active);active=[]
    if active:groups.append(active)
    def entry(parts,number):
        selected=[f for part in parts for f in part];a=selected[0];b=selected[-1]
        spans=[dict(start_frame=p[0]['frame_number'],end_frame=p[-1]['frame_number'],
            start_time=p[0]['timestamp_seconds'],end_time=p[-1]['timestamp_seconds']+1/fps) for p in parts]
        return dict(region_number=number,start_frame=a['frame_number'],end_frame=b['frame_number'],
            start_time=a['timestamp_seconds'],end_time=b['timestamp_seconds']+1/fps,
            duration_seconds=b['timestamp_seconds']+1/fps-a['timestamp_seconds'],
            number_of_frames_in_span=b['frame_number']-a['frame_number']+1,interaction_evidence_frames=len(selected),
            observed_regions=spans,merged_gaps=[dict(start_frame=x['end_frame']+1,end_frame=y['start_frame']-1,
                number_of_frames=y['start_frame']-x['end_frame']-1) for x,y in zip(spans,spans[1:])],
            strong_frames=sum(f['evidence_state']=='strong_interaction_evidence' for f in selected),
            possible_frames=sum(f['evidence_state']=='possible_interaction_evidence' for f in selected),
            sampled_evidence=True)
    raw=[entry([g],i+1) for i,g in enumerate(groups)];merged=[]
    for group in groups:
        if merged and group[0]['timestamp_seconds']-merged[-1][-1][-1]['timestamp_seconds']-1/fps<=gap_seconds+1e-9:
            merged[-1].append(group)
        else:merged.append([group])
    return raw,[entry(g,i+1) for i,g in enumerate(merged)]


def motion_on_source_grid(region, original, fps, hands):
    """Spread measured sample displacement over elapsed source frames.

    This reconstructs a motion *rate* on the original time grid solely for the
    unchanged smoothing/segmentation routines. It does not create detections,
    hand landmarks or HOI labels. Missing selected-hand detections reset the
    comparison; gaps between selected timestamps are not missing video time.
    """
    selected=[f for i,f in sorted(original.items()) if region['start_frame']<=i<=region['end_frame']]
    compact={j:dict(timestamp_ms=f['timestamp_seconds']*1000,hands=[dict(h,hand_index=h['hand_id']) for h in f['hands']]) for j,f in enumerate(selected)}
    compact_region=dict(region,start_frame=0,end_frame=len(selected)-1)
    measured=hands.analyze_region(compact_region,compact,fps)
    records={i:dict(frame=i,timestamp_ms=i/fps*1000,time_seconds=i/fps,detected_hands=0,
        valid_hand_motion_comparisons=0,hand_motions=[],overall_motion_intensity=None,interpolated_rate=True)
        for i in range(region['start_frame'],region['end_frame']+1)}
    for j,row in enumerate(measured['per_frame_motion']):
        current=selected[j]['frame_number'];records[current]['detected_hands']=len(selected[j]['hands'])
        if j==0:continue
        previous=selected[j-1]['frame_number'];dt=selected[j]['timestamp_seconds']-selected[j-1]['timestamp_seconds']
        elapsed_source_frames=dt*fps
        for i in range(previous+1,current+1):
            motions=[]
            for motion in row['hand_motions']:
                m=deepcopy(motion);m.update(previous_frame=i-1,measured_previous_frame=previous,measured_current_frame=current)
                m['movements']={k:v/elapsed_source_frames for k,v in motion['movements'].items()}
                for k in ('overall_hand_motion_mean','overall_finger_motion_mean','overall_motion_intensity'):m[k]/=elapsed_source_frames
                motions.append(m)
            records[i].update(hand_motions=motions,valid_hand_motion_comparisons=len(motions),
                overall_motion_intensity=sum(m['overall_motion_intensity'] for m in motions)/len(motions) if motions else None,
                interpolated_rate=i!=current)
    return dict(region,per_frame_motion=list(records.values()),
        valid_consecutive_hand_motion_comparisons=sum(r['valid_hand_motion_comparisons'] for r in records.values()),
        measured_sample_hand_comparisons=measured['valid_consecutive_hand_motion_comparisons'],
        rate_resampling='Normalized displacement / elapsed source-frame duration; synthetic rate grid is not detector evidence.')


def interaction_summary(segment, frames, source):
    selected=[f for i,f in frames.items() if segment['start_frame']<=i<=segment['end_frame']]
    n=len(selected)
    return dict(number_of_frames=n,hand_detection_rate_percent=100*sum(bool(f['hands']) for f in selected)/n if n else 0,
        strong_interaction_percent=100*sum(f['evidence_state']=='strong_interaction_evidence' for f in selected)/n if n else 0,
        possible_interaction_percent=100*sum(f['evidence_state']=='possible_interaction_evidence' for f in selected)/n if n else 0,
        target_presence_rate_percent=100*sum(bool(f['target_detections']) for f in selected)/n if n else 0,
        **{k:source[k] for k in ('semantic_tool_candidate','localization_tool_candidate','tool_identity_agreement','tool_identity_unresolved')})
