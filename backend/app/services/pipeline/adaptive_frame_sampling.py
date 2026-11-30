"""Deterministic, non-semantic full-timeline motion scan and heavy-frame plan."""
from dataclasses import dataclass, asdict
import bisect
import math


@dataclass(frozen=True)
class SamplingConfig:
    base_fps: float = 5.0
    dense_fps: float = 10.0
    motion_width: int = 160
    motion_threshold: float = 0.01  # mean absolute grayscale difference / 255
    activity_padding_seconds: float = 0.5
    activity_merge_gap_seconds: float = 0.1

    def __post_init__(self):
        for name in ('base_fps', 'dense_fps', 'motion_threshold'):
            if not math.isfinite(getattr(self,name)) or getattr(self,name)<=0:
                raise ValueError('Invalid '+name)
        if self.dense_fps<self.base_fps or self.motion_width<1:
            raise ValueError('Dense rate must cover base rate; width must be positive')
        for name in ('activity_padding_seconds','activity_merge_gap_seconds'):
            if not math.isfinite(getattr(self,name)) or getattr(self,name)<0:
                raise ValueError('Invalid '+name)


DEFAULT_CONFIG = SamplingConfig()


def merge_windows(windows, gap=0.0):
    result=[]
    for start,end in sorted(windows):
        if start>end:raise ValueError('Reversed activity window')
        if result and start<=result[-1][1]+gap+1e-12:
            result[-1][1]=max(end,result[-1][1])
        else:result.append([start,end])
    return result


def timestamp_samples(timestamps, rate, start=0.0, end=None):
    """Choose nearest decoded timestamp to regular time ticks, earlier wins ties."""
    if not timestamps:return []
    if not math.isfinite(rate) or rate<=0:raise ValueError('Invalid sample rate')
    end=timestamps[-1] if end is None else min(end,timestamps[-1])
    chosen=[];tick=0
    while start+tick/rate<=end+1e-12:
        time=start+tick/rate;right=bisect.bisect_left(timestamps,time)
        options=[i for i in (right-1,right) if 0<=i<len(timestamps)]
        chosen.append(min(options,key=lambda i:(abs(timestamps[i]-time),i)))
        tick+=1
    return sorted(set(chosen))


def select_frames(timestamps, scores, duration, config=DEFAULT_CONFIG):
    if len(timestamps)!=len(scores) or not timestamps:raise ValueError('Incomplete motion scan')
    if any(not math.isfinite(t) for t in timestamps) or any(b<=a for a,b in zip(timestamps,timestamps[1:])):
        raise ValueError('Decoded timestamps must increase strictly')
    if any(not math.isfinite(s) or s<0 for s in scores):raise ValueError('Invalid motion score')
    windows=merge_windows([(max(0,t-config.activity_padding_seconds),min(duration,t+config.activity_padding_seconds))
        for t,s in zip(timestamps,scores) if s>=config.motion_threshold],config.activity_merge_gap_seconds)
    base=set(timestamp_samples(timestamps,config.base_fps));base.update((0,len(timestamps)-1))
    # A dense window refines the existing base ticks rather than superimposing
    # two incompatible grids (5+12 FPS). Include each base tick then fill its
    # interval to ensure maximum dense spacing without extra near-duplicates.
    anchored=set()
    for left,right in zip(sorted(base),sorted(base)[1:]):
        if any(timestamps[right]>=a and timestamps[left]<=b for a,b in windows):
            count=max(1,math.floor((timestamps[right]-timestamps[left])*config.dense_fps+.5))
            for k in range(1,count):
                t=timestamps[left]+(timestamps[right]-timestamps[left])*k/count
                pos=bisect.bisect_left(timestamps,t)
                anchored.add(min((i for i in (pos-1,pos) if 0<=i<len(timestamps)),key=lambda i:(abs(timestamps[i]-t),i)))
    final=sorted(base|anchored)
    return dict(config=asdict(config),duration_seconds=duration,activity_windows_seconds=windows,
        base_selected_frames=len(base),adaptive_added_frames=len(set(final)-base),final_unique_selected_frames=len(final),
        original_total_frames=len(timestamps),reduction_percent=100*(1-len(final)/len(timestamps)),
        selected_frames=[dict(frame_number=i,timestamp_seconds=timestamps[i],base_selected=i in base) for i in final])


def scan_video(video, metadata, config=DEFAULT_CONFIG):
    import cv2
    import numpy as np
    cap=cv2.VideoCapture(str(video));scores=[];times=[];previous=None;used_fallback=False
    try:
        for index in range(metadata['total_frames']):
            ok,bgr=cap.read()
            if not ok:raise ValueError('Motion scan decoding ended prematurely')
            t=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            # Some constant-FPS codecs expose no presentation timestamps.
            # Explicitly record the metadata-FPS fallback; never assume 30 FPS.
            if not math.isfinite(t) or (times and t<=times[-1]):
                t=index/metadata['fps'];used_fallback=True
            times.append(t)
            width=min(config.motion_width,bgr.shape[1]);height=max(1,round(bgr.shape[0]*width/bgr.shape[1]))
            gray=cv2.resize(cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY),(width,height),interpolation=cv2.INTER_AREA)
            scores.append(float(np.mean(cv2.absdiff(gray,previous)))/255 if previous is not None else 0.)
            previous=gray
    finally:cap.release()
    step=times[-1]-times[-2] if len(times)>1 else 1/metadata['fps']
    plan=select_frames(times,scores,times[-1]+step,config)
    plan.update(source_fps=metadata['fps'],timestamp_source='decoded presentation timestamps with metadata-FPS fallback' if used_fallback else 'decoded presentation timestamps',
        timeline=[dict(frame_number=i,timestamp_seconds=t,motion_score=scores[i]) for i,t in enumerate(times)])
    return plan
