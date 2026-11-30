import math
from PIL import Image, ImageDraw
from .common import research, save
from . import sampled_temporal


def run(ctx):
    import cv2
    source=ctx.data['hoi']; fps=source['video_metadata']['fps']
    helpers=research('build_generic_motion_segments')
    hands=research('build_temporal_hand_motion_evidence')
    candidates=research('build_motion_action_segments')
    consolidation=research('consolidate_motion_action_segments')
    folder=ctx.folder('motion_segmentation')
    original={f['frame_number']:f for f in source['per_frame_results']}
    frames={i:dict(timestamp_ms=f['timestamp_seconds']*1000,hands=[dict(h,hand_index=h['hand_id']) for h in f['hands']]) for i,f in original.items()}
    cap=cv2.VideoCapture(str(ctx.video)); regions=[]; sheets=[]
    try:
        for r in source['merged_temporal_regions']:
            region=dict(region_id=r['region_number'],start_frame=r['start_frame'],end_frame=r['end_frame'],
                start_time_seconds=r['start_time'],end_time_seconds=r['end_time'],duration_seconds=r['duration_seconds'])
            motion=(sampled_temporal.motion_on_source_grid(region,original,fps,hands) if 'frame_selection' in source else hands.analyze_region(region,frames,fps))
            timeline=source['frame_selection']['timeline']
            for record in motion['per_frame_motion']:
                record['time_seconds']=timeline[record['frame']]['timestamp_seconds']
                record['timestamp_ms']=record['time_seconds']*1000
            initial=candidates.analyze_region(motion,fps,5,.75,math.ceil(.4*fps),max(0,.4-1/fps))
            final=consolidation.consolidate_region(initial,fps,max(0,.8-1/fps))
            for s in initial['segments']:
                helpers.coverage_times(s,fps)
                a,b=s['start_frame'],s['end_frame']
                s.update(start_time_seconds=timeline[a]['timestamp_seconds'],end_time_seconds=timeline[b+1]['timestamp_seconds'] if b+1<len(timeline) else source['frame_selection']['duration_seconds'])
            for s in final['consolidated_segments']:
                helpers.coverage_times(s,fps)
                if 'frame_selection' in source:
                    timeline=source['frame_selection']['timeline']
                    a,b=s['start_frame'],s['end_frame']
                    start=timeline[a]['timestamp_seconds']
                    end=timeline[b+1]['timestamp_seconds'] if b+1<len(timeline) else source['frame_selection']['duration_seconds']
                    s.update(start_time_seconds=start,end_time_seconds=end,duration_seconds=end-start)
                s['segment_id']=f"R{r['region_number']}-S{s['consolidated_segment_number']}"
                s['interaction_evidence']=(sampled_temporal.interaction_summary(s,original,source) if 'frame_selection' in source else helpers.interaction_summary(s,original,source))
                sheet=helpers.extract_visuals(cap,s,folder/s['segment_id'].lower().replace('-','_'),fps)
                visual=s['visual_evidence']
                from .dev2_evidence import authoritative_visual_timestamps
                authoritative_visual_timestamps(visual,timeline)
                visual['parent_region_keyframes']=[dict(path=p,decoded_timestamp=t,parent_region_id=r['region_number']) for p,t in zip(visual['image_paths'],visual['representative_timestamps_seconds'])]
                sheets.append((s,sheet))
            combined=dict(initial,**{k:v for k,v in final.items() if k not in initial})
            combined.update(consolidated_segments=final['consolidated_segments'],boundary_evidence=final['boundary_evidence'],
                per_frame_motion=motion['per_frame_motion'],raw_candidate_segments=initial['segments'])
            helpers.diagnostic(combined,folder/f"region_{r['region_number']}_motion.png")
            regions.append(combined)
    finally: cap.release()
    for region in regions:
        pool=[row for s in region['consolidated_segments'] for row in s['visual_evidence']['parent_region_keyframes']]
        for s in region['consolidated_segments']:s['visual_evidence']['parent_region_keyframes']=pool
    overview=Image.new('RGB',(1200,210*len(sheets)),'white')
    for i,(s,sheet) in enumerate(sheets):
        ImageDraw.Draw(overview).text((10,210*i+8),f"{s['segment_id']} | {s['start_time_seconds']:.3f}Ã¢â‚¬â€œ{s['end_time_seconds']:.3f} s",font=helpers.font(22),fill='black')
        thumb=sheet.copy(); thumb.thumbnail((1180,165)); overview.paste(thumb,(10,210*i+42))
    overview_path=folder/'overview.jpg'; overview.save(overview_path,quality=95)
    result=dict(video_metadata=source['video_metadata'],regions=regions,overview_path=str(overview_path),
        parameters=dict(smoothing_window_frames=5,peak_threshold_k=.75,minimum_peak_distance_seconds=.4,preferred_duration_seconds=.8))
    ctx.data['motion']=result
    return [('motion_segments_json',save(folder/'motion_segments.json',result)),('visual_evidence',overview_path)]
