"""Fixed V2-verb/V4-noun/V3-action fusion; selection never receives labels."""
import numpy as np
from frozen_classifier import head_metrics,map_targets,IGNORE
from hierarchy_consistency import rank_scores
from soft_probability_fusion import EPS,WEIGHTS,candidate_mapping,fuse_probabilities,change_accounting
from integrity import digest


def align_saved_records(rows,metadata,records,annotation_required=True):
    """Canonical ordering with strict ID, recording, source and PTS identity."""
    if len(rows)!=len(metadata) or any(r['split']!='val' for r in rows):raise ValueError('Fusion alignment requires VAL metadata')
    index={}
    for record in records:
        key=record['instance_id']
        if key in index:raise ValueError('Duplicate saved prediction instance: '+key)
        index[key]=record
    ids=[r['instance_id'] for r in rows]
    if len(ids)!=len(set(ids)) or set(index)!=set(ids):raise ValueError('Saved/authoritative prediction IDs differ')
    aligned=[]
    for row,meta in zip(rows,metadata):
        key=row['instance_id'];record=index[key]
        if meta['instance']!=row:raise ValueError('Feature/authoritative source labels or split differ: '+key)
        expected=dict(instance_id=key,split='val',recording_id=row['recording_id'],source_sha256=row['source']['source_sha256'],
            provenance_sha256=digest(meta['extraction_provenance']))
        if annotation_required:expected['annotation_sha256']=row['annotation_sha256']
        for name,value in expected.items():
            if record.get(name)!=value:raise ValueError('Prediction provenance differs: '+key+'/'+name)
        aligned.append(record)
    return aligned


def select_fusions(verb_logits,noun_v3_logits,noun_v4_logits,action_logits,mapping,taxonomy):
    """One fixed formula, full candidates, stable ties, no labels or knobs."""
    candidates=candidate_mapping(mapping,taxonomy)
    ranked=dict(verb=rank_scores(verb_logits,mapping['heads']['verb']),
        noun_v3=rank_scores(noun_v3_logits,mapping['heads']['noun']),
        noun_v4=rank_scores(noun_v4_logits,mapping['heads']['noun']),
        action=rank_scores(action_logits,mapping['heads']['action']))
    previous=fuse_probabilities({k:ranked['noun_v3' if k=='noun' else k]['probabilities'] for k in WEIGHTS},candidates)
    current=fuse_probabilities({k:ranked['noun_v4' if k=='noun' else k]['probabilities'] for k in WEIGHTS},candidates)
    return dict(candidates=candidates,ranked=ranked,previous=previous,current=current)


def verify_previous_fusion(selection,records,previous_report,mapping):
    """No baseline rewrite: reject any unreproduced saved prediction or score."""
    previous=selection['previous'];ids=selection['candidates']['action_official_ids']
    if len(records)!=len(previous['scores']):raise ValueError('Previous fusion prediction count differs')
    for i,record in enumerate(records):
        if record.get('fused_action_top1')!=int(ids[previous['top1_local'][i]]) or record.get('fused_action_top5')!=ids[previous['top5_local'][i]].tolist():
            raise ValueError('Previous soft-fusion winners did not reproduce: '+record['instance_id'])
        scores=np.asarray(record.get('fused_log_scores'),dtype=np.float64)
        if scores.shape!=previous['scores'][i].shape or not np.isfinite(scores).all() or not np.allclose(scores,previous['scores'][i],rtol=0,atol=1e-8):
            raise ValueError('Previous fixed fusion scores did not reproduce: '+record['instance_id'])
    if previous_report.get('eps')!=EPS or previous_report.get('weights')!=WEIGHTS:
        raise ValueError('Previous fusion fixed policy differs')


def verify_metrics(actual,expected,name):
    for key in ('evaluated_instances','coverage','macro_f1_class_scope'):
        if actual[key]!=expected[key]:raise ValueError(name+' metric denominator/convention differs: '+key)
    for key in ('accuracy','macro_f1','top5_accuracy'):
        if actual[key] is None or expected[key] is None or abs(actual[key]-expected[key])>1e-12:
            raise ValueError(name+' metrics did not reproduce: '+key)
    if actual['per_class']!=expected['per_class']:raise ValueError(name+' per-class baseline did not reproduce')


def accounting(old,new,truth):
    result=change_accounting(old,new,truth)
    result['unchanged_correct']=result['correct_to_same_correct']
    if sum(result[k] for k in ('wrong_to_correct','correct_to_wrong','wrong_to_different_wrong','unchanged_correct','unchanged_wrong'))!=result['evaluated_instances']:
        raise ValueError('Prediction-change categories do not partition the denominator')
    return result


def build_report(selection,rows,mapping,previous_report):
    # All fused scores/top1/top5 already fixed before introducing GT here.
    targets={k:v.numpy() for k,v in map_targets(rows,mapping).items()}
    ranked=selection['ranked'];previous=selection['previous'];current=selection['current']
    truth=targets['action'];head=mapping['heads']['action']
    raw=head_metrics(ranked['action']['logits'],truth,head)
    before=head_metrics(previous['scores'],truth,head);after=head_metrics(current['scores'],truth,head)
    verify_metrics(before,previous_report['fused_action_metrics'],'Previous soft fusion')
    verify_metrics(raw,previous_report['original_action_metrics'],'Raw Action V3')
    raw_top=ranked['action']['top5_local'][:,0];old=previous['top1_local'];new=current['top1_local']
    changes=[dict(official_action_id=a['official_id'],label=a['label'],support=a['support'],
        raw_v3_f1=r['f1'],previous_fusion_f1=a['f1'],new_fusion_f1=b['f1'],signed_difference=b['f1']-a['f1'])
        for r,a,b in zip(raw['per_class'],before['per_class'],after['per_class'])]
    deltas={}
    for name,baseline in (('previous_soft_fusion',before),('raw_action_v3',raw)):
        deltas[name]={k:dict(baseline=baseline[k],new=after[k],signed_absolute_change=after[k]-baseline[k],
            percentage_point_change=100*(after[k]-baseline[k])) for k in ('accuracy','macro_f1','top5_accuracy','coverage')}
    eligible=truth!=IGNORE;changed=old!=new
    report=dict(formula=previous_report['formula'],eps=EPS,weights=WEIGHTS.copy(),
        systems=dict(raw_action_v3=raw,previous_soft_fusion=before,new_best_head_soft_fusion=after),metric_comparisons=deltas,
        new_best_head_fusion_beats_previous_soft_fusion_macro_f1=after['macro_f1']>before['macro_f1'],
        new_best_head_fusion_beats_raw_v3_macro_f1=after['macro_f1']>raw['macro_f1'],
        change_accounting=dict(versus_previous_soft_fusion=accounting(old,new,truth),versus_raw_v3=accounting(raw_top,new,truth)),
        noun_v4_winner_changes=dict(all_val_instances=len(rows),winners_changed=int(changed.sum()),winners_unchanged=int((~changed).sum()),
            changed_fraction=float(changed.mean()),eligible_action_instances=int(eligible.sum()),eligible_winners_changed=int((changed&eligible).sum()),
            interpretation='only the noun distribution changes; verb/action heads and fixed fusion rule are identical'),
        counts=dict(val_instances=len(rows),noun_in_vocab_instances=int((targets['noun']!=IGNORE).sum()),noun_oov_instances=int((targets['noun']==IGNORE).sum()),eligible_action_instances=int(eligible.sum())),
        scoreability={k:selection['candidates'][k] for k in ('eligible_action_classes','scoreable_action_classes','unscoreable_action_classes','noun_absent_action_classes')},
        per_class_f1=changes,
        largest_positive_f1_changes=sorted((r for r in changes if r['signed_difference']>0),key=lambda r:(-r['signed_difference'],r['official_action_id']))[:10],
        largest_negative_f1_changes=sorted((r for r in changes if r['signed_difference']<0),key=lambda r:(r['signed_difference'],r['official_action_id']))[:10],
        previous_soft_fusion_reproduced=True)
    return report,targets
