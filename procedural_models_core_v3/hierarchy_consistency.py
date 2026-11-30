"""Pure offline taxonomy diagnostics. Rerank selection has no GT argument."""
from collections import Counter
import numpy as np
from frozen_classifier import head_metrics, map_targets, IGNORE


def align_val_records(mean_records, temporal_records):
    def index(records):
        result={}
        for meta in records:
            row=meta['instance'];key=row['instance_id']
            if row['split']!='val':raise ValueError('Hierarchy prediction audit is VAL only')
            if key in result:raise ValueError('Duplicate cache instance ID: '+key)
            result[key]=meta
        return result
    mean,temporal=index(mean_records),index(temporal_records)
    if mean.keys()!=temporal.keys():raise ValueError('Mean/temporal cache instance IDs differ')
    for key in mean:
        if mean[key]['instance']!=temporal[key]['instance']:
            raise ValueError('Cache split/labels/source metadata disagree: '+key)
        if mean[key]['extraction_provenance']!=temporal[key]['extraction_provenance']:
            raise ValueError('Cache extraction provenance disagrees: '+key)
    return [mean[key]['instance'] for key in mean]


def action_pairs(taxonomy, action_head):
    ids=action_head['local_to_official']
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate eligible official action ID')
    result=[]
    for official in ids:
        row=taxonomy['actions'].get(official)
        if not isinstance(row,dict) or row.get('action_id')!=official:
            raise ValueError('Eligible action lacks one unique official taxonomy record: '+str(official))
        v,n=row.get('verb_id'),row.get('noun_id')
        if type(v) is not int or type(n) is not int or v not in taxonomy['verbs'] or n not in taxonomy['nouns']:
            raise ValueError('Invalid official action verb/noun mapping')
        result.append((v,n))
    return np.asarray(result,dtype=np.int64)


def rank_scores(scores, head):
    logits=np.asarray(scores)
    ids=np.asarray(head['local_to_official'],dtype=np.int64)
    if len(set(ids.tolist()))!=len(ids) or logits.ndim!=2 or logits.shape[1]!=len(ids) or not len(logits) or not np.isfinite(logits).all():
        raise ValueError('Invalid head logits/official class mapping')
    # Stable class-order tie break matches the original head evaluator.
    order=np.argsort(-logits,axis=1,kind='stable')[:,:min(5,len(ids))]
    shifted=logits.astype(np.float64)-logits.max(axis=1,keepdims=True)
    probabilities=np.exp(shifted);probabilities/=probabilities.sum(axis=1,keepdims=True)
    return dict(logits=logits,probabilities=probabilities,top5_local=order,top5_official=ids[order],top1_official=ids[order[:,0]])


def consistency_rerank(action_logits, verb_top1, noun_top1, pairs):
    """Fixed zero-parameter prediction-only selection; no labels or confidences."""
    scores=np.asarray(action_logits);v=np.asarray(verb_top1);n=np.asarray(noun_top1);pairs=np.asarray(pairs)
    if scores.ndim!=2 or pairs.shape!=(scores.shape[1],2) or v.shape!=(len(scores),) or n.shape!=(len(scores),) or not np.isfinite(scores).all():
        raise ValueError('Invalid rerank prediction dimensions')
    order=np.argsort(-scores,axis=1,kind='stable')[:,:min(5,scores.shape[1])]
    candidates=pairs[order]
    matches=(candidates[:,:,0]==v[:,None])&(candidates[:,:,1]==n[:,None])
    # Softmax preserves the original logit ordering; first matching candidate is
    # therefore highest original action probability, including stable ties.
    first=matches.argmax(axis=1)
    selected=np.where(matches.any(axis=1),order[np.arange(len(scores)),first],order[:,0])
    return selected, matches.sum(axis=1)


def counted(mask,denominator=None):
    mask=np.asarray(mask,dtype=bool);denominator=len(mask) if denominator is None else denominator
    count=int(mask.sum())
    return dict(count=count,denominator=int(denominator),percentage=100*count/denominator if denominator else None)


def structural_metrics(ranked,pairs):
    v,n,a=(ranked[k] for k in ('verb','noun','action'))
    top=pairs[a['top5_local'][:,0]];five=pairs[a['top5_local']]
    vt,nt=v['top1_official'],n['top1_official']
    v1=top[:,0]==vt;n1=top[:,1]==nt
    v5=(top[:,0,None]==v['top5_official']).any(axis=1)
    n5=(top[:,1,None]==n['top5_official']).any(axis=1)
    av=five[:,:,0]==vt[:,None];an=five[:,:,1]==nt[:,None];both=(av&an).sum(axis=1)
    return dict(
        action_top1_verb_matches_verb_top1=counted(v1),
        action_top1_noun_matches_noun_top1=counted(n1),
        action_top1_matches_both_top1=counted(v1&n1),
        action_top1_verb_in_verb_top5=counted(v5),
        action_top1_noun_in_noun_top5=counted(n5),
        action_top1_matches_both_top5_sets=counted(v5&n5),
        action_top5_has_verb_top1_match=counted(av.any(axis=1)),
        action_top5_has_noun_top1_match=counted(an.any(axis=1)),
        action_top5_has_joint_top1_match=counted((av&an).any(axis=1)),
        joint_matching_action_top5_candidate_counts=dict(zero=counted(both==0),exactly_one=counted(both==1),more_than_one=counted(both>1)))


def hard_metrics(prediction,targets,head):
    """Hard-label metrics only: do not manufacture reranked probabilities/top5."""
    prediction=np.asarray(prediction);targets=np.asarray(targets);valid=targets!=IGNORE
    size=len(head['local_to_official']);truth=targets[valid];pred=prediction[valid]
    if ((truth<0)|(truth>=size)|(pred<0)|(pred>=size)).any():raise ValueError('Invalid compact metric label')
    matrix=np.zeros((size,size),dtype=np.int64);np.add.at(matrix,(truth,pred),1)
    support=matrix.sum(axis=1);drawn=matrix.sum(axis=0);tp=matrix.diagonal()
    precision=np.divide(tp,drawn,out=np.zeros(size,dtype=float),where=drawn!=0)
    recall=np.divide(tp,support,out=np.zeros(size,dtype=float),where=support!=0)
    f1=np.divide(2*precision*recall,precision+recall,out=np.zeros(size,dtype=float),where=precision+recall!=0)
    errors=[dict(true_official_id=head['local_to_official'][i],predicted_official_id=head['local_to_official'][j],count=int(matrix[i,j]))
        for i,j in zip(*np.nonzero(matrix)) if i!=j]
    errors.sort(key=lambda r:(-r['count'],r['true_official_id'],r['predicted_official_id']))
    return dict(evaluated_instances=len(truth),accuracy=float(tp.sum()/len(truth)) if len(truth) else None,
        macro_f1=float(f1.mean()) if len(truth) else None,
        macro_f1_class_scope='fixed head vocabulary; zero-support classes contribute zero',
        per_class=[dict(official_id=head['local_to_official'][i],label=head['labels'][i],support=int(support[i]),
            precision=float(precision[i]),recall=float(recall[i]),f1=float(f1[i])) for i in range(size)],confusion_top20=errors[:20])


def score_diagnostics(ranked,rows,mapping,taxonomy,pairs,reranked):
    # Labels enter only HERE, after the prediction-only rerank has been fixed.
    targets={k:v.numpy() for k,v in map_targets(rows,mapping).items()}
    metrics={k:head_metrics(ranked[k]['logits'],targets[k],mapping['heads'][k]) for k in ('verb','noun','action')}
    noun_oov=targets['noun']==IGNORE;eligible=targets['action']!=IGNORE
    metrics['noun'].update(oov_val_count=int(noun_oov.sum()),oov_percentage=100*float(noun_oov.mean()),
        oov_instances=[dict(instance_id=r['instance_id'],official_noun_id=r['noun_id'],status='OOV_TRAIN_UNSEEN') for i,r in enumerate(rows) if noun_oov[i]])
    metrics['action']['eligible_val_coverage']=metrics['action']['coverage']
    a=ranked['action'];old=a['top5_local'][:,0];truth=targets['action']
    correct=eligible&(old==truth);wrong=eligible&~correct
    gt5=(a['top5_local']==truth[:,None]).any(axis=1)&eligible
    opportunities=wrong & gt5
    gtverb=np.asarray([r['verb_id'] for r in rows]);gtnoun=np.asarray([r['noun_id'] for r in rows])
    vt=ranked['verb']['top1_official'];nt=ranked['noun']['top1_official']
    v1=gtverb==vt;n1=gtnoun==nt
    v5=(gtverb[:,None]==ranked['verb']['top5_official']).any(axis=1)
    n5=(gtnoun[:,None]==ranked['noun']['top5_official']).any(axis=1)
    opportunities_count=int(opportunities.sum());eligible_count=int(eligible.sum())
    def among(mask):return counted(mask[opportunities],opportunities_count)
    top_pair=pairs[old];v_disagree=top_pair[:,0]!=vt;n_disagree=top_pair[:,1]!=nt
    rescue=dict(definition='diagnostic opportunities only; GT never selects a prediction',
        A_wrong_top1_gt_in_action_top5=counted(opportunities[eligible],eligible_count),
        B_gt_verb_equals_verb_top1=among(v1),C_gt_noun_equals_noun_top1=among(n1),D_gt_matches_both_top1=among(v1&n1),
        E_gt_verb_in_verb_top5=among(v5),E_gt_noun_in_noun_top5=among(n5),E_gt_pair_in_both_top5=among(v5&n5),
        wrong_top1_gt_not_in_top5=counted((wrong&~gt5)[eligible]),
        correct_action_verb_disagrees=counted((correct&v_disagree)[eligible]),
        correct_action_noun_disagrees=counted((correct&n_disagree)[eligible]),
        correct_action_any_head_disagrees=counted((correct&(v_disagree|n_disagree))[eligible]),
        correct_action_both_heads_disagree=counted((correct&v_disagree&n_disagree)[eligible]))
    new_correct=eligible&(reranked==truth);changed=old!=reranked
    original=hard_metrics(old,truth,mapping['heads']['action']);new=hard_metrics(reranked,truth,mapping['heads']['action'])
    changes=dict(predictions_changed=int((changed&eligible).sum()),predictions_changed_all_val=int(changed.sum()),
        wrong_to_correct=int((wrong&new_correct).sum()),correct_to_wrong=int((correct&~new_correct).sum()),
        wrong_to_different_wrong=int((wrong&~new_correct&changed).sum()),correct_to_same_correct=int((correct&~changed).sum()),
        unchanged_wrong=int((wrong&~changed).sum()),net_correct_gain_loss=int(new_correct.sum()-correct.sum()),
        evaluated_instances=eligible_count)
    delta_f1=new['macro_f1']-original['macro_f1'];delta_accuracy=new['accuracy']-original['accuracy']
    f1_changes=[dict(official_action_id=a['official_id'],label=a['label'],support=a['support'],original_f1=a['f1'],reranked_f1=b['f1'],
        signed_change=b['f1']-a['f1']) for a,b in zip(original['per_class'],new['per_class'])]
    positives=sorted((r for r in f1_changes if r['signed_change']>0),key=lambda r:(-r['signed_change'],r['official_action_id']))[:10]
    negatives=sorted((r for r in f1_changes if r['signed_change']<0),key=lambda r:(r['signed_change'],r['official_action_id']))[:10]
    def inconsistencies(kind,mask,head_prediction):
        counter=Counter((int(head_prediction[i]),int(a['top1_official'][i])) for i in np.flatnonzero(mask))
        return [dict(head_official_id=ident,head_label=taxonomy[kind+'s'][ident],action_official_id=action,
            action_label=taxonomy['actions'][action]['action'],action_taxonomy_head_id=taxonomy['actions'][action][kind+'_id'],count=count)
            for (ident,action),count in sorted(counter.items(),key=lambda item:(-item[1],item[0]))]
    return dict(head_metrics=metrics,rescue_opportunities=rescue,
        rerank=dict(original=original,reranked=new,signed_accuracy_change=delta_accuracy,accuracy_change_percentage_points=100*delta_accuracy,
            signed_macro_f1_change=delta_f1,macro_f1_change_percentage_points=100*delta_f1,changes=changes,
            consistency_rerank_beats_v3_macro_f1=bool(delta_f1>0),interpretation='one fixed hypothetical audit rule; not a final fusion strategy'),
        per_class_action_f1_changes=f1_changes,largest_positive_f1_changes=positives,largest_negative_f1_changes=negatives,
        inconsistent_verb_action_pairs=inconsistencies('verb',v_disagree,vt),inconsistent_noun_action_pairs=inconsistencies('noun',n_disagree,nt))


def build_diagnostics(scores,rows,mapping,taxonomy):
    if len(rows)!=len({r['instance_id'] for r in rows}) or any(r['split']!='val' for r in rows):
        raise ValueError('Only unique VAL instances may be audited')
    ranked={k:rank_scores(scores[k],mapping['heads'][k]) for k in ('verb','noun','action')}
    if any(len(v['logits'])!=len(rows) for v in ranked.values()):raise ValueError('VAL prediction counts differ')
    pairs=action_pairs(taxonomy,mapping['heads']['action'])
    selected,matches=consistency_rerank(ranked['action']['logits'],ranked['verb']['top1_official'],ranked['noun']['top1_official'],pairs)
    report=score_diagnostics(ranked,rows,mapping,taxonomy,pairs,selected)
    report['structural_consistency']=structural_metrics(ranked,pairs)
    return report,ranked,selected,matches,pairs
