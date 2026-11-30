"""Source-time chunk plan; selected evidence never becomes a dense frame index."""
import math
from dataclasses import dataclass
from .common import PipelineError

@dataclass(frozen=True)
class ChunkConfig:
    owned_seconds:float=12.0
    overlap_seconds:float=1.0
    def __post_init__(self):
        if not math.isfinite(self.owned_seconds) or self.owned_seconds<=0 or not math.isfinite(self.overlap_seconds) or self.overlap_seconds<0:
            raise ValueError('Chunk durations must be finite, owned > 0 and overlap >= 0')

def plan_chunks(selection,config=None):
    config=config or ChunkConfig();duration=selection['duration_seconds'];frames=selection['selected_frames']
    if not math.isfinite(duration) or duration<=0:raise PipelineError('Invalid source duration for chunks')
    ids=[f['frame_number'] for f in frames];times=[f['timestamp_seconds'] for f in frames]
    if len(ids)!=len(set(ids)) or ids!=sorted(ids) or times!=sorted(times) or any(not math.isfinite(t) or not 0<=t<duration for t in times):
        raise PipelineError('Invalid selected source frame/timestamp accounting')
    chunks=[];index=0
    while index*config.owned_seconds<duration:
        a=index*config.owned_seconds;b=min(duration,(index+1)*config.owned_seconds)
        c=max(0,a-config.overlap_seconds);d=min(duration,b+config.overlap_seconds)
        selected=[dict(f) for f in frames if c<=f['timestamp_seconds']<d]
        owned=[f['frame_number'] for f in selected if a<=f['timestamp_seconds']<b]
        chunks.append(dict(chunk_index=index,owned_start=a,owned_end=b,context_start=c,context_end=d,
            selected_frames=selected,selected_frame_count=len(selected),owned_frame_ids=owned))
        index+=1
    if [i for c in chunks for i in c['owned_frame_ids']]!=ids:raise PipelineError('Chunk ownership differs from adaptive selection')
    return chunks

def combine_chunks(chunks,values,selection):
    if len(chunks)!=len(values):raise PipelineError('Incomplete local chunks')
    owned={};seen={}
    for spec,value in zip(chunks,values):
        expected={f['frame_number']:f for f in spec['selected_frames']}
        rows=value['per_frame_results']
        if [f['frame_number'] for f in rows]!=list(expected):raise PipelineError('Chunk frame accounting differs')
        for row in rows:
            i=row['frame_number'];source=expected[i]
            if row['timestamp_seconds']!=source['timestamp_seconds'] or row.get('selection')!=source:raise PipelineError('Chunk source timestamp/reason changed')
            if i in seen and seen[i]!=source:raise PipelineError('Overlap source mismatch')
            seen[i]=source
            if i in spec['owned_frame_ids']:
                if i in owned:raise PipelineError('Duplicate local ownership')
                owned[i]=row
    frames=[owned[i] for i in sorted(owned)]
    if [f['frame_number'] for f in frames]!=[f['frame_number'] for f in selection['selected_frames']]:raise PipelineError('Combined evidence lost selected frames')
    return frames
