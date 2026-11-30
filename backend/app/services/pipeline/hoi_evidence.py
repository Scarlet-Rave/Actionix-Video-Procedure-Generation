import math
from types import SimpleNamespace
from PIL import Image
from .common import PipelineError, research, save
from .detector import landmarker, extract_hands, roi_boxes
from .adaptive_frame_sampling import scan_video
from . import sampled_temporal


def run(ctx):
    import cv2
    module=research('build_full_video_generic_hoi_evidence')
    spatial=research('test_generic_object_hand_detection').spatial
    settings=SimpleNamespace(spatial_distance=.08,compact_roi_area=.3,compact_full_area=.12)
    meta=ctx.data['metadata']; w,h=meta['width'],meta['height']; fps=meta['fps']
    folder=ctx.folder('hoi_evidence')
    plan=ctx.data.get('frame_selection') or scan_video(ctx.video,meta)
    save(folder/'frame_selection.json',plan)
    chosen={f['frame_number']:f['timestamp_seconds'] for f in plan['selected_frames']}
    cap=cv2.VideoCapture(str(ctx.video))
    calls_before=ctx.detector.boxes_call_count
    frames=[]
    try:
        with landmarker() as marker:
            for index in range(meta['total_frames']):
                ok,bgr=cap.read()
                if not ok: raise PipelineError('Video decoding ended before the expected final frame.')
                if index not in chosen:continue
                rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB); image=Image.fromarray(rgb)
                hands=extract_hands(marker,rgb,index,fps,w,h,timestamp_seconds=chosen[index])
                targets=ctx.detector.boxes(image,ctx.data['target'])
                for i,target in enumerate(targets): target['detection_id']=i
                rois,tools=roi_boxes(ctx.detector,image,hands,ctx.data['tool_candidates'],index,fps)
                for tool in tools:
                    tool['maximum_target_iou']=max((module.iou(tool['bbox_xyxy_pixels'],t['bbox_xyxy_pixels']) for t in targets),default=0.)
                hand_target=[]
                for target in targets:
                    for hand in hands:
                        association=spatial(target['bbox_xyxy_pixels'],hand,w,h,.08,.02)
                        association['target_detection_id']=target['detection_id']; hand_target.append(association)
                tool_target=[dict(tool_detection_id=t['detection_id'],target_detection_id=b['detection_id'],
                    **module.relation(t['bbox_xyxy_pixels'],b['bbox_xyxy_pixels'],w,h)) for t in tools for b in targets]
                state,signals=module.assign_state(hands,targets,tools,hand_target,tool_target,settings)
                frames.append(dict(frame_number=index,timestamp_seconds=chosen[index],hands=hands,number_of_hands=len(hands),
                    target_detections=targets,candidate_tool_detections=tools,hand_rois=rois,
                    spatial_evidence=dict(hand_target=hand_target,tool_target=tool_target),evidence_signals=signals,evidence_state=state))
                if len(frames)%25==0:
                    save(folder/'frame_progress.json',dict(processed=len(frames),total=len(chosen),last_source_frame=index))
    finally:
        cap.release()
        detector_calls=ctx.detector.boxes_call_count-calls_before
        ctx.release_detector()
    save(folder/'frame_progress.json',dict(processed=len(frames),total=len(chosen),last_source_frame=frames[-1]['frame_number']))
    raw,merged=sampled_temporal.temporal_regions(frames,fps)
    if not merged: raise PipelineError('No supported hand-object interaction region was found.')
    semantic=ctx.data['semantic_tool']; local=ctx.data['localization_tool']
    result=dict(video_metadata=meta,frame_selection=plan,grounding_dino_calls=detector_calls,mediapipe_analyzed_frames=len(frames),per_frame_results=frames,raw_temporal_regions=raw,merged_temporal_regions=merged,
        target_prompt=ctx.data['target'],semantic_tool_candidate=semantic,localization_tool_candidate=local,
        tool_identity_agreement=semantic==local,tool_identity_unresolved=True,exact_tool_identity_confirmed=False,
        limitations='Spatial proximity is evidence only; candidate labels remain unconfirmed.')
    ctx.data['hoi']=result
    return [('hoi_evidence_json',save(folder/'full_video_generic_hoi_evidence.json',result))]
