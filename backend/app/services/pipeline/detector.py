import math
from .common import PROJECT, research


class Detector:
    def __init__(self):
        import torch
        import groundingdino.datasets.transforms as T
        from groundingdino.util.inference import load_model, predict
        self.boxes_call_count = 0
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = load_model(str(PROJECT/'GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py'),
            str(PROJECT/'GroundingDINO/groundingdino/models/GroundingDINO/weights/groundingdino_swint_ogc.pth'), device=self.device).to(self.device)
        self.predict = predict
        self.transform = T.Compose([T.RandomResize([800], max_size=1333), T.ToTensor(), T.Normalize([.485,.456,.406], [.229,.224,.225])])

    def boxes(self, image, prompt, offset=(0,0)):
        import torch
        self.boxes_call_count += 1
        tensor, _ = self.transform(image, None)
        with torch.inference_mode():
            boxes, scores, phrases = self.predict(self.model, tensor, prompt, .35, .25, device=self.device)
        w, h = image.size
        output = []
        for box, score, phrase in zip(boxes.tolist(), scores.tolist(), phrases):
            cx, cy, bw, bh = box
            local = [max(0,(cx-bw/2)*w), max(0,(cy-bh/2)*h), min(w,(cx+bw/2)*w), min(h,(cy+bh/2)*h)]
            full = [local[0]+offset[0], local[1]+offset[1], local[2]+offset[0], local[3]+offset[1]]
            if full[2]>full[0] and full[3]>full[1]:
                output.append(dict(prompt=prompt, confidence=score, phrase=phrase, bbox_xyxy_pixels=full,
                                   bbox_xyxy_local_pixels=local, bbox_cxcywh_normalized=box))
        return output


def landmarker():
    import mediapipe as mp
    return mp.tasks.vision.HandLandmarker.create_from_options(mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(PROJECT/'models/mediapipe/hand_landmarker.task')),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=.5, min_hand_presence_confidence=.5, min_tracking_confidence=.5))


def hands_from(landmarks):
    result=[]
    for index,(points,categories) in enumerate(zip(landmarks.hand_landmarks,landmarks.handedness)):
        if len(points)!=21:
            raise ValueError('Incomplete hand landmarks')
        result.append(dict(hand_id=index,handedness=categories[0].category_name,handedness_score=float(categories[0].score),
            landmarks=[dict(landmark_id=i,x=float(p.x),y=float(p.y),z=float(p.z)) for i,p in enumerate(points)]))
    return result


def extract_hands(marker, rgb, index, fps, w, h, timestamp_seconds=None):
    import mediapipe as mp
    result=hands_from(marker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),round((index/fps if timestamp_seconds is None else timestamp_seconds)*1000)))
    for hand in result:
        p=hand['landmarks']
        hand['bbox_xyxy_pixels']=[min(a['x'] for a in p)*w,min(a['y'] for a in p)*h,max(a['x'] for a in p)*w,max(a['y'] for a in p)*h]
    return result


def roi_boxes(detector, image, hands, prompts, frame_number, fps):
    module=research('refine_tool_localization_roi')
    geometry=research('test_generic_object_hand_detection')
    w,h=image.size
    rois=[]; detections=[]; seen=set()
    for hand in hands:
        roi=module.make_roi({'hands':hands},hand['hand_id'],w,h,2.5,.12,{'detections':[]})
        key=tuple(sorted(roi['hand_ids']))
        if key in seen: continue
        seen.add(key); roi['roi_id']=len(rois); rois.append(roi)
        x1,y1,x2,y2=roi['roi_xyxy_full_frame']
        crop=image.crop((x1,y1,x2,y2))
        for prompt in prompts:
            for d in detector.boxes(crop,prompt,(x1,y1)):
                b=d['bbox_xyxy_pixels']; area=(b[2]-b[0])*(b[3]-b[1])
                associations=[geometry.spatial(b,a,w,h,.08,.02) for a in hands]
                minimum=min(a['minimum_fingertip_distance_normalized'] for a in associations)
                roi_area=area/(crop.width*crop.height); full_area=area/(w*h)
                inside=sum(t['inside_object_box'] for a in associations for t in a['fingertip_distances'])
                support=min(1,.3/max(roi_area,1e-9))*min(1,.12/max(full_area,1e-9))*math.exp(-minimum/.06)
                d.update(detection_id=len(detections),roi_id=roi['roi_id'],frame_number=frame_number,timestamp_seconds=frame_number/fps,
                    roi_box_area_percentage=roi_area*100,full_frame_box_area_percentage=full_area*100,
                    hand_spatial_evidence=associations,minimum_fingertip_distance_normalized=minimum,
                    maximum_hand_iou=max(a['hand_object_iou'] for a in associations),fingertips_inside_box=inside,
                    fingertip_associated=minimum<=.08,localization_support=support)
                detections.append(d)
    return rois,detections
