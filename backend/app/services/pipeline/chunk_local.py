"""Chunked local perception; same detector/MediaPipe/HOI rules on selected frames."""
from .common import PipelineError,research,read,save
from .chunk_plan import ChunkConfig,plan_chunks,combine_chunks
from .unit_store import store_for,digest
from . import sampled_temporal

def detector_setup(ctx):
    # Actual model loading is deferred until the first incomplete local chunk.
    ctx.data.update(semantic_tool='handheld tool',localization_tool='handheld tool',tool_candidates=list(ctx.client.config.tool_prompts))
    value=dict(semantic_tool_candidate='handheld tool',localization_tool_candidate='handheld tool',tool_identity_unresolved=True,
        exact_tool_identity_confirmed=False,tool_detection_prompts=list(ctx.client.config.tool_prompts),source='Generic vocabulary; perception is persisted per chunk.')
    return [('hand_detection_setup_json',save(ctx.folder('hand_object_detection')/'object_hand_detection.json',value))]

def perceive(ctx,spec):
    import cv2
    from PIL import Image
    from types import SimpleNamespace
    from .detector import Detector,landmarker,extract_hands,roi_boxes
    if not spec['selected_frames']:return dict(per_frame_results=[],grounding_dino_calls=0,mediapipe_analyzed_frames=0)
    if ctx.detector is None:ctx.client.release();ctx.detector=Detector()
    module=research('build_full_video_generic_hoi_evidence');spatial=research('test_generic_object_hand_detection').spatial
    settings=SimpleNamespace(spatial_distance=.08,compact_roi_area=.3,compact_full_area=.12)
    meta=ctx.data['metadata'];w,h=meta['width'],meta['height'];fps=meta['fps']
    chosen={f['frame_number']:f for f in spec['selected_frames']};a=min(chosen);b=max(chosen)
    cap=cv2.VideoCapture(str(ctx.video));calls=ctx.detector.boxes_call_count;frames=[]
    try:
        if not cap.isOpened():raise PipelineError('Chunk video cannot be decoded')
        cap.set(cv2.CAP_PROP_POS_FRAMES,a)
        if int(cap.get(cv2.CAP_PROP_POS_FRAMES))!=a:raise PipelineError('Decoder did not seek to the required source frame')
        with landmarker() as marker:
            for index in range(a,b+1):
                ok,bgr=cap.read()
                if not ok:raise PipelineError('Chunk decoding ended before expected source frame')
                if index not in chosen:continue
                selected=chosen[index];timestamp=selected['timestamp_seconds']
                rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);image=Image.fromarray(rgb)
                hands=extract_hands(marker,rgb,index,fps,w,h,timestamp_seconds=timestamp)
                targets=ctx.detector.boxes(image,ctx.data['target'])
                for i,target in enumerate(targets):target['detection_id']=i
                rois,tools=roi_boxes(ctx.detector,image,hands,ctx.data['tool_candidates'],index,fps)
                for tool in tools:tool['maximum_target_iou']=max((module.iou(tool['bbox_xyxy_pixels'],t['bbox_xyxy_pixels']) for t in targets),default=0.)
                associations=[]
                for target in targets:
                    for hand in hands:
                        association=spatial(target['bbox_xyxy_pixels'],hand,w,h,.08,.02);association['target_detection_id']=target['detection_id'];associations.append(association)
                relations=[dict(tool_detection_id=t['detection_id'],target_detection_id=b['detection_id'],**module.relation(t['bbox_xyxy_pixels'],b['bbox_xyxy_pixels'],w,h)) for t in tools for b in targets]
                state,signals=module.assign_state(hands,targets,tools,associations,relations,settings)
                frames.append(dict(frame_number=index,timestamp_seconds=timestamp,selection=selected,
                    selected_frame_reason='base' if selected.get('base_selected') else 'adaptive_activity',hands=hands,number_of_hands=len(hands),
                    target_detections=targets,candidate_tool_detections=tools,hand_rois=rois,spatial_evidence=dict(hand_target=associations,tool_target=relations),
                    evidence_signals=signals,evidence_state=state))
    finally:cap.release()
    return dict(per_frame_results=frames,grounding_dino_calls=ctx.detector.boxes_call_count-calls,mediapipe_analyzed_frames=len(frames))

def validate_local(value,spec):
    expected=spec['selected_frames'];rows=value.get('per_frame_results',[])
    if len(rows)!=len(expected):return ['Chunk selected-frame count differs']
    if any(r.get('frame_number')!=f['frame_number'] or r.get('timestamp_seconds')!=f['timestamp_seconds'] or r.get('selection')!=f for r,f in zip(rows,expected)):
        return ['Chunk source index/timestamp/reason differs']
    return []

def run(ctx):
    store=store_for(ctx);selection=ctx.data['frame_selection'];config=ctx.client.config
    chunks=plan_chunks(selection,ChunkConfig(config.chunk_owned_seconds,config.chunk_overlap_seconds))
    save(ctx.folder('discovery')/'chunk_plan.json',chunks);values=[]
    for spec in chunks:store.register('local',spec['chunk_index'],spec,digest(spec))
    try:
        for i,spec in enumerate(chunks):
            store.progress(f'Local chunk {i+1}/{len(chunks)}',25+20*i/len(chunks))
            value=store.run('local',i,spec,digest(spec),lambda spec=spec:(perceive(ctx,spec),{}),lambda v,spec=spec:validate_local(v,spec))
            values.append(value)
            store.progress(f'Local chunk {i+1}/{len(chunks)} saved',25+20*(i+1)/len(chunks))
    finally:ctx.release_detector()
    frames=combine_chunks(chunks,values,selection);meta=ctx.data['metadata'];raw,merged=sampled_temporal.temporal_regions(frames,meta['fps'])
    if not merged:raise PipelineError('No supported hand-object interaction region was found.')
    result=dict(video_metadata=meta,frame_selection=selection,grounding_dino_calls=sum(v['grounding_dino_calls'] for v in values),
        mediapipe_analyzed_frames=sum(v['mediapipe_analyzed_frames'] for v in values),unique_selected_frames=len(frames),
        per_frame_results=frames,raw_temporal_regions=raw,merged_temporal_regions=merged,target_prompt=ctx.data['target'],
        semantic_tool_candidate=ctx.data['semantic_tool'],localization_tool_candidate=ctx.data['localization_tool'],
        tool_identity_agreement=ctx.data['semantic_tool']==ctx.data['localization_tool'],tool_identity_unresolved=True,exact_tool_identity_confirmed=False,
        limitations='Spatial proximity only; overlap context deduplicated by time-based owner; candidates unconfirmed.')
    ctx.data['hoi']=result;folder=ctx.folder('hoi_evidence');save(folder/'frame_selection.json',selection)
    return [('hoi_evidence_json',save(folder/'full_video_generic_hoi_evidence.json',result))]

def temporal(ctx):
    from .motion_segmentation import run
    store_for(ctx).progress('Temporal consolidation',45);return run(ctx)

def documents(ctx):
    from .document_generation import run
    from .qwen_only_generation import finalize
    finalize(ctx)  # Pure checkpoint/template validation; no model call or DB procedure rewrite.
    store_for(ctx).progress('Finalizing documents',90);return run(ctx)
