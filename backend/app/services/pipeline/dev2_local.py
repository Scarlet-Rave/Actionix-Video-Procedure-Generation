"""Chunked local perception; same detector/MediaPipe/HOI rules on selected frames."""
from .common import PipelineError,research,read,save
from .chunk_plan import ChunkConfig,plan_chunks,combine_chunks
from .unit_store import store_for,digest
from . import dev2_signals as sampled_temporal
from .dev2_cache import FrameCache,image_landmarker
import base64,time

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
    from .detector import Detector,extract_hands,roi_boxes
    landmarker=image_landmarker
    if not spec['selected_frames']:return dict(per_frame_results=[],grounding_dino_calls=0,mediapipe_analyzed_frames=0)
    module=research('build_full_video_generic_hoi_evidence');spatial=research('test_generic_object_hand_detection').spatial
    settings=SimpleNamespace(spatial_distance=.08,compact_roi_area=.3,compact_full_area=.12)
    meta=ctx.data['metadata'];w,h=meta['width'],meta['height'];fps=meta['fps']
    chosen={f['frame_number']:f for f in spec['selected_frames']};a=min(chosen);b=max(chosen)
    from .unit_store import store_for
    cache=FrameCache(ctx.workspace,store_for(ctx).contract)
    detector_seconds=hand_seconds=0.;cache_hits=0
    cached={i:cache.get(selected) for i,selected in chosen.items()}
    if all(v is not None for v in cached.values()):
        return dict(per_frame_results=list(cached.values()),grounding_dino_calls=0,mediapipe_analyzed_frames=0,detector_seconds=0.,hand_seconds=0.,cache_hits=len(cached))
    if ctx.detector is None:ctx.client.release();ctx.detector=Detector()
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
                if cached[index] is not None:
                    frames.append(cached[index]);cache_hits+=1;continue
                rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);image=Image.fromarray(rgb)
                began=time.perf_counter();hands=extract_hands(marker,rgb,index,fps,w,h,timestamp_seconds=timestamp);hand_seconds+=time.perf_counter()-began
                began=time.perf_counter()
                targets=ctx.detector.boxes(image,ctx.data['target'])
                for i,target in enumerate(targets):target['detection_id']=i
                rois,tools=roi_boxes(ctx.detector,image,hands,ctx.data['tool_candidates'],index,fps)
                if not hands:
                    tools=ctx.detector.boxes(image,' . '.join(dict.fromkeys(ctx.data['tool_candidates'])))
                    for i,tool in enumerate(tools):tool.update(detection_id=i,minimum_fingertip_distance_normalized=1.,roi_box_area_percentage=100.,full_frame_box_area_percentage=100.,fingertips_inside_box=0,maximum_hand_iou=0.,origin='full_frame_no_hand_candidate')
                detector_seconds+=time.perf_counter()-began
                for tool in tools:
                    tool['maximum_target_iou']=max((module.iou(tool['bbox_xyxy_pixels'],t['bbox_xyxy_pixels']) for t in targets),default=0.)
                    tool.update(frame_index=index,decoded_timestamp=timestamp,derived_fps_timestamp=index/fps,timestamp_seconds=timestamp)
                associations=[]
                for target in targets:
                    for hand in hands:
                        association=spatial(target['bbox_xyxy_pixels'],hand,w,h,.08,.02);association['target_detection_id']=target['detection_id'];associations.append(association)
                relations=[dict(tool_detection_id=t['detection_id'],target_detection_id=b['detection_id'],**module.relation(t['bbox_xyxy_pixels'],b['bbox_xyxy_pixels'],w,h)) for t in tools for b in targets]
                state,signals=module.assign_state(hands,targets,tools,associations,relations,settings)
                frames.append(dict(frame_number=index,timestamp_seconds=timestamp,selection=selected,
                    selected_frame_reason='base' if selected.get('base_selected') else 'adaptive_activity',hands=hands,number_of_hands=len(hands),
                    target_detections=targets,candidate_tool_detections=tools,hand_rois=rois,spatial_evidence=dict(hand_target=associations,tool_target=relations),
                    evidence_signals=signals,evidence_state=state,
                    appearance_grid=base64.b64encode(cv2.resize(cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY),(ctx.client.config.appearance_grid_width,ctx.client.config.appearance_grid_height)).tobytes()).decode('ascii')))
                cache.put(selected,frames[-1])
    finally:cap.release()
    return dict(per_frame_results=frames,grounding_dino_calls=ctx.detector.boxes_call_count-calls,mediapipe_analyzed_frames=len(frames)-cache_hits,detector_seconds=detector_seconds,hand_seconds=hand_seconds,cache_hits=cache_hits)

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
    frames=combine_chunks(chunks,values,selection);meta=ctx.data['metadata'];frames=sampled_temporal.enrich(frames,meta,config);raw,merged=sampled_temporal.temporal_regions(frames,meta['fps'],config.continuity_gap_seconds)
    result=dict(video_metadata=meta,frame_selection=selection,grounding_dino_calls=sum(v['grounding_dino_calls'] for v in values),
        mediapipe_analyzed_frames=sum(v['mediapipe_analyzed_frames'] for v in values),unique_selected_frames=len(frames),
        per_frame_results=frames,raw_temporal_regions=raw,merged_temporal_regions=merged,target_prompt=ctx.data['target'],
        semantic_tool_candidate=ctx.data['semantic_tool'],localization_tool_candidate=ctx.data['localization_tool'],
        tool_identity_agreement=ctx.data['semantic_tool']==ctx.data['localization_tool'],tool_identity_unresolved=True,exact_tool_identity_confirmed=False,
        limitations='Multi-signal candidate changes, not verified action/identity; overlap context deduplicated by source-time owner; candidates unconfirmed.')
    result['development_diagnostics']=dict(generation='FYP-PIPELINE-DEV-2.0.0',total_selected_frames=len(frames),unique_perception_frames=len(frames),duplicate_overlap_frames_avoided=sum(len(c['selected_frames']) for c in chunks)-len(frames),
        frames_with_hands=sum(bool(f['hands']) for f in frames),frames_without_hands_retained=sum(not f['hands'] and f['evidence_state'] in (sampled_temporal.STRONG,sampled_temporal.POSSIBLE) for f in frames),
        evidence_counts={state:sum(f['evidence_state']==state for f in frames) for state in (sampled_temporal.STRONG,sampled_temporal.POSSIBLE,sampled_temporal.WEAK,sampled_temporal.INSUFFICIENT)},
        temporal_regions=len(merged),representative_frame_fallback_count=0,representative_frame_fallback_maximum_timestamp_distance=0.,detector_seconds=sum(v.get('detector_seconds',0) for v in values),hand_detection_seconds=sum(v.get('hand_seconds',0) for v in values),cache_hits=sum(v.get('cache_hits',0) for v in values),hand_detection_mode='IMAGE; chunk-order-independent caching')
    save(ctx.folder('development')/'diagnostics.json',result['development_diagnostics'])
    ctx.data['hoi']=result;folder=ctx.folder('hoi_evidence');save(folder/'frame_selection.json',selection)
    path=save(folder/'full_video_generic_hoi_evidence.json',result)
    if not merged:raise PipelineError('DEV-2 no supported multi-signal interaction region; local evidence and diagnostics preserved')
    return [('hoi_evidence_json',path)]

def temporal(ctx):
    from .dev2_temporal import run
    store_for(ctx).progress('Temporal consolidation',45)
    began=time.perf_counter();outputs=run(ctx)
    diagnostic=read(ctx.folder('development')/'diagnostics.json')
    diagnostic.update(reconstruction_seconds=time.perf_counter()-began,temporal_segments=sum(len(r['consolidated_segments']) for r in ctx.data['motion']['regions']))
    save(ctx.folder('development')/'diagnostics.json',diagnostic);return outputs

def documents(ctx):
    from .document_generation import run
    from .dev2_generation import finalize
    finalize(ctx)  # Pure checkpoint/template validation; no model call or DB procedure rewrite.
    store_for(ctx).progress('Finalizing documents',90);return run(ctx)
