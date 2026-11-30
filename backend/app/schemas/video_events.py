"""Candidate events and rank evidence; raw Phase 3B predictions stay separate."""
from typing import Literal
from pydantic import Field, model_validator
from .recognition import Contract, Finite
from .video_clip import ClipVideo
from .video_scan import ScanPolicy, ScanResult


class OfficialLabel(Contract):
    official_id: int = Field(ge=0)
    label: str


class ActionRankSupport(Contract):
    official_id: int = Field(ge=0)
    points: int = Field(ge=1)
    top1_count: int = Field(ge=0)
    summed_rank: int = Field(ge=1)
    rank_counts: list[int] = Field(min_length=5,max_length=5)
    supporting_window_indices: list[int] = Field(min_length=1)


class RankSupport(Contract):
    points_by_rank: tuple[Literal[5],Literal[4],Literal[3],Literal[2],Literal[1]] = (5,4,3,2,1)
    winner_official_id: int = Field(ge=0)
    candidates: list[ActionRankSupport] = Field(min_length=5)
    tie_breakers: tuple[Literal['top1_count_desc'],Literal['summed_rank_asc'],Literal['official_id_asc']] = (
        'top1_count_desc','summed_rank_asc','official_id_asc')


class CandidateEvent(Contract):
    event_index: int = Field(ge=0)
    start: Finite = Field(ge=0)
    end: Finite = Field(gt=0)
    action: OfficialLabel
    verb: OfficialLabel
    noun: OfficialLabel
    member_window_indices: list[int] = Field(min_length=1)
    member_window_count: int = Field(ge=1)
    rank_support: RankSupport
    source: Literal['deterministic_temporal_consensus'] = 'deterministic_temporal_consensus'


class TimelineIntegrity(Contract):
    training: Literal[False] = False
    GT_used: Literal[False] = False
    thresholds_used: Literal[False] = False
    learned_smoothing: Literal[False] = False
    raw_predictions_preserved: Literal[True] = True
    weights_tuned: Literal[False] = False
    model_calls_in_consolidation: Literal[False] = False
    files_written: Literal[False] = False


class EventTimeline(Contract):
    format: Literal['CORE_VIDEO_EVENT_TIMELINE_V1']
    video: ClipVideo
    scan_policy: ScanPolicy
    events: list[CandidateEvent] = Field(min_length=1,max_length=10000)
    raw_scan: ScanResult
    integrity: TimelineIntegrity

    @model_validator(mode='after')
    def source_accounting(self):
        if self.video != self.raw_scan.video or self.scan_policy != self.raw_scan.scan_policy:
            raise ValueError('Timeline source/policy differs from preserved raw scan')
        next_window = 0
        for index,event in enumerate(self.events):
            owned=list(range(next_window,next_window+event.member_window_count))
            if event.event_index!=index or event.member_window_indices!=owned:
                raise ValueError('Candidate events must own consecutive windows exactly once')
            members=self.raw_scan.windows[next_window:next_window+event.member_window_count]
            if not members or len(members)!=event.member_window_count:
                raise ValueError('Candidate event refers to absent windows')
            if event.start!=min(w.requested_segment.start for w in members) or event.end!=max(w.requested_segment.end for w in members):
                raise ValueError('Candidate timing differs from source window bounds')
            if event.rank_support.winner_official_id!=event.action.official_id:
                raise ValueError('Candidate action differs from rank winner')
            next_window+=event.member_window_count
        if next_window!=len(self.raw_scan.windows):
            raise ValueError('Candidate timeline lost source windows')
        return self

