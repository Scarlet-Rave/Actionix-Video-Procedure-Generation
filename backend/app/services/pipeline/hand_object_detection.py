import math
from PIL import Image, ImageDraw
from .common import QWEN, research, save
from .detector import Detector, landmarker, extract_hands, roi_boxes


def run(ctx):
    import cv2
    folder=ctx.folder('hand_object_detection')
    sample=research('test_generic_object_hand_detection')
    refine=research('refine_tool_identity')
    roi_module=research('refine_tool_localization_roi')
    discovery=ctx.data['discovery']; meta=ctx.data['metadata']
    indices=[s['frame_number'] for s in meta['sampled_frames']]
    prompts=sample.prompts_from_discovery(discovery,['hand tool','tool'])
    ctx.client.release()
    ctx.detector=Detector()
    cap=cv2.VideoCapture(str(ctx.video))
    frames=[]; images=[]
    try:
        with landmarker() as marker:
            for index in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES,index); ok,bgr=cap.read()
                if not ok: raise ValueError('Sample decode failed')
                rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB); image=Image.fromarray(rgb)
                hands=extract_hands(marker,rgb,index,meta['fps'],image.width,image.height)
                detections=[]
                for p in prompts:
                    for d in ctx.detector.boxes(image,p['prompt']):
                        associations=[sample.spatial(d['bbox_xyxy_pixels'],h,image.width,image.height,.15,.05) for h in hands]
                        d.update(spatial_evidence=associations,spatially_associated_with_any_hand=any(a['spatially_associated'] for a in associations))
                        detections.append(d)
                frames.append(dict(frame_number=index,timestamp_seconds=index/meta['fps'],number_of_hands=len(hands),hands=hands,detections=detections))
                images.append(image)
    finally:
        cap.release()
    stats=[sample.statistics_for(p['prompt'],frames) for p in prompts]
    sampled=dict(video_metadata=meta,candidate_tools=discovery['candidate_tools'],candidate_targets=discovery['candidate_targets'],
        prompts_tested=prompts,per_frame_results=frames,prompt_ranking=sorted(stats,key=lambda d:d['detection_evidence_score'],reverse=True))
    save(folder/'sampled_detection.json',sampled)
    overview=folder/'sampled_detection_overview.jpg'
    sample.render_sheet(frames,images,[p['prompt'] for p in prompts],overview,overview=True)
    try:
        useful,tool_names=refine.select_frames(sampled,8)
    except ValueError:
        useful=[f for f in frames if f['hands']]
        useful=useful[:8]
        tool_names=set(discovery['candidate_tools'])
    refinement=None
    selected=[]; crop_tiles=[]
    for frame in useful:
        image=images[indices.index(frame['frame_number'])]
        try:
            box,hand_id,_=refine.hand_crop(frame,tool_names,image.width,image.height,1.)
        except ValueError:
            hand_id=frame['hands'][0]['hand_id']
            box=roi_module.make_roi(frame,hand_id,image.width,image.height,3.,.12,{'detections':[]})['roi_xyxy_full_frame']
        crop=image.crop(box)
        crop_path=folder/f"crop_{frame['frame_number']:06d}.jpg"; crop.save(crop_path,quality=95)
        tile=Image.new('RGB',(480,302),'white')
        tile.paste(crop.resize((480,270)),(0,32))
        ImageDraw.Draw(tile).text((8,8),f"Frame {frame['frame_number']} | {frame['timestamp_seconds']:.3f} s",font=research('discover_video_objects').font(18),fill='black')
        crop_tiles.append(tile); selected.append((frame,image,hand_id,box))
    # No tool label is supplied to Qwen; hand-centered frames may improve its
    # automatic candidate hypotheses. No useful hands means no forced identity.
    ctx.release_detector()
    if crop_tiles:
        sheet=Image.new('RGB',(480*min(4,len(crop_tiles)),302*math.ceil(len(crop_tiles)/4)),'white')
        for i,tile in enumerate(crop_tiles): sheet.paste(tile,((i%4)*480,(i//4)*302))
        sheet_path=folder/'tool_refinement_contact_sheet.jpg'; sheet.save(sheet_path,quality=95)
        def validate(data):
            try: refine.parse(__import__('json').dumps(data)); return []
            except (ValueError,TypeError) as error: return ['Invalid refinement fields: '+str(error)]
        inference_folder=folder/'tool_refinement_inference'
        # Keep every previous raw response at its original path as well as the
        # normal failed-stage archive made by Runner before a retry.
        if inference_folder.exists():
            attempt=1
            while (inference_folder/f'retry_{attempt}').exists():attempt+=1
            inference_folder=inference_folder/f'retry_{attempt}'
        refinement=ctx.client.interpret(QWEN,refine.PROMPT,refine.SCHEMA,validate,
            inference_folder,images=[sheet_path],normalizer=refine.normalize)
    ctx.client.release()
    ctx.detector=Detector()
    semantic=refinement['primary_candidate'] if refinement else (discovery['candidate_tools'][0] if discovery['candidate_tools'] else None)
    candidates=refinement['recommended_grounding_dino_prompts'] if refinement else discovery['candidate_tools']
    verified=[]
    for frame,image,hand_id,box in selected:
        rois,ds=roi_boxes(ctx.detector,image,frame['hands'],candidates,frame['frame_number'],meta['fps'])
        for d in ds:
            overlap=max((sample.iou(d['bbox_xyxy_pixels'],p['bbox_xyxy_pixels']) for p in frame['detections']
                         if p['prompt'] in discovery['candidate_targets']),default=0.)
            d['localization_support']*=(1-overlap)**2
        verified.append(dict(frame_number=frame['frame_number'],hands=frame['hands'],rois=rois,detections=ds))
    ranking=sorted([roi_module.summarize(p,verified) for p in candidates],key=lambda d:d['roi_tool_localization_score'],reverse=True) if verified else []
    local=ranking[0]['prompt'] if ranking else semantic
    ctx.data.update(semantic_tool=semantic,localization_tool=local,tool_candidates=list(dict.fromkeys(p for p in (semantic,local) if p)))
    result=dict(sampled_detection_path=str(folder/'sampled_detection.json'),qwen_refinement=refinement,
        semantic_tool_candidate=semantic,localization_tool_candidate=local,tool_identity_agreement=semantic==local,
        exact_tool_identity_confirmed=False,tool_identity_unresolved=True,verification_frames=verified,localization_candidate_rank=ranking)
    path=save(folder/'object_hand_detection.json',result)
    return [('hand_object_detection_json',path),('visual_evidence',overview)]
