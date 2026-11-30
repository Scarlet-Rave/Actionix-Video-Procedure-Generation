"""Fixed equal-weight probability fusion. Selection functions never receive GT."""
import numpy as np
from frozen_classifier import head_metrics,map_targets,IGNORE
from hierarchy_consistency import action_pairs,rank_scores

EPS=1e-12
WEIGHTS={'action':1.0,'verb':1.0,'noun':1.0}


def candidate_mapping(mapping,taxonomy):
    pairs=action_pairs(taxonomy,mapping['heads']['action'])
    inverses={}
    for kind in ('verb','noun','action'):
        ids=mapping['heads'][kind]['local_to_official']
        if len(ids)!=len(set(ids)) or any(type(i) is not int for i in ids):raise ValueError('Invalid/duplicate official class map')
        inverses[kind]={official:local for local,official in enumerate(ids)}
    missing_verb=[int(i) for i in np.flatnonzero([v not in inverses['verb'] for v in pairs[:,0]])]
    missing_noun=[int(i) for i in np.flatnonzero([n not in inverses['noun'] for n in pairs[:,1]])]
    if missing_verb or missing_noun:
        affected=sorted(set(missing_verb+missing_noun))
        ids=mapping['heads']['action']['local_to_official']
        raise ValueError('Locked action map incompatible: unscoreable_actions_count='+str(len(affected))+
            '; noun_absent_count='+str(len(missing_noun))+'; official_action_ids='+str([ids[i] for i in affected]))
    return dict(pairs=pairs,verb_indices=np.asarray([inverses['verb'][int(v)] for v in pairs[:,0]],dtype=np.int64),
        noun_indices=np.asarray([inverses['noun'][int(n)] for n in pairs[:,1]],dtype=np.int64),
        action_official_ids=np.asarray(mapping['heads']['action']['local_to_official'],dtype=np.int64),
        head_sizes={k:len(v) for k,v in inverses.items()},eligible_action_classes=len(pairs),
        scoreable_action_classes=len(pairs),unscoreable_action_classes=0,noun_absent_action_classes=0)


def validate_probabilities(probabilities,candidates):
    if not isinstance(probabilities,dict) or set(probabilities)!=set(WEIGHTS):raise ValueError('All three probability distributions are required')
    checked={};n=None
    for kind in ('action','verb','noun'):
        values=np.asarray(probabilities[kind])
        if values.ndim!=2 or values.shape[1]!=candidates['head_sizes'][kind] or not len(values) or not np.issubdtype(values.dtype,np.floating):
            raise ValueError('Malformed probability matrix: '+kind)
        if not np.isfinite(values).all() or (values<0).any() or (values>1).any():raise ValueError('Non-finite/out-of-range probabilities: '+kind)
        if not np.allclose(values.sum(axis=1),1.,rtol=0,atol=1e-8):raise ValueError('Probability rows must sum to one: '+kind)
        if n is not None and len(values)!=n:raise ValueError('Head probability instance counts disagree')
        n=len(values);checked[kind]=values.astype(np.float64,copy=False)
    return checked


def fuse_probabilities(probabilities,candidates):
    """Full candidate set; fixed eps1e-12 and weights1/1/1, no GT/tuning knobs."""
    p=validate_probabilities(probabilities,candidates)
    vi,ni=candidates['verb_indices'],candidates['noun_indices']
    scores=np.log(p['action']+EPS)+np.log(p['verb'][:,vi]+EPS)+np.log(p['noun'][:,ni]+EPS)
    if scores.shape!=(len(p['action']),candidates['eligible_action_classes']) or not np.isfinite(scores).all():
        raise ValueError('Invalid fused full-candidate scores')
    order=np.argsort(-scores,axis=1,kind='stable')
    return dict(scores=scores,top1_local=order[:,0],top5_local=order[:,:min(5,len(vi))])


def statistics(values):
    values=np.asarray(values,dtype=np.float64)
    if not np.isfinite(values).all():raise ValueError('Non-finite diagnostic values')
    if not len(values):return dict(count=0,min=None,median=None,mean=None,max=None,std=None,p05=None,p25=None,p75=None,p95=None)
    return dict(count=len(values),min=float(values.min()),median=float(np.median(values)),mean=float(values.mean()),max=float(values.max()),
        std=float(values.std()),**{name:float(np.quantile(values,q)) for name,q in [('p05',.05),('p25',.25),('p75',.75),('p95',.95)]})


def change_accounting(old,new,truth):
    valid=truth!=IGNORE;correct=old==truth;new_correct=new==truth;changed=old!=new
    return dict(evaluated_instances=int(valid.sum()),predictions_changed=int((valid&changed).sum()),
        wrong_to_correct=int((valid&~correct&new_correct).sum()),correct_to_wrong=int((valid&correct&~new_correct).sum()),
        wrong_to_different_wrong=int((valid&~correct&~new_correct&changed).sum()),correct_to_same_correct=int((valid&correct&~changed).sum()),
        unchanged_wrong=int((valid&~correct&~changed).sum()),net_correct_gain_loss=int((valid&new_correct).sum()-(valid&correct).sum()),
        top1_equal=int((valid&~changed).sum()),top1_different=int((valid&changed).sum()),
        all_val_top1_equal=int((~changed).sum()),all_val_top1_different=int(changed.sum()))


def contribution_diagnostics(probabilities,candidates,old,new,eligible):
    p=probabilities;indices=np.arange(len(old));vi,ni=candidates['verb_indices'],candidates['noun_indices']
    old_terms=dict(action=p['action'][indices,old],verb=p['verb'][indices,vi[old]],noun=p['noun'][indices,ni[old]])
    new_terms=dict(action=p['action'][indices,new],verb=p['verb'][indices,vi[new]],noun=p['noun'][indices,ni[new]])
    deltas={k:np.log(new_terms[k]+EPS)-np.log(old_terms[k]+EPS) for k in WEIGHTS}
    changed=old!=new;higher_v=new_terms['verb']>old_terms['verb'];higher_n=new_terms['noun']>old_terms['noun']
    def summary(mask):
        return dict(changed_instances=int(mask.sum()),higher_verb_support=int((mask&higher_v).sum()),higher_noun_support=int((mask&higher_n).sum()),
            both_higher_verb_noun=int((mask&higher_v&higher_n).sum()),verb_only_higher=int((mask&higher_v&~higher_n).sum()),
            noun_only_higher=int((mask&~higher_v&higher_n).sum()),neither_higher=int((mask&~higher_v&~higher_n).sum()),
            fused_winner_action_probability_higher=int((mask&(new_terms['action']>old_terms['action'])).sum()),
            fused_winner_action_probability_lower=int((mask&(new_terms['action']<old_terms['action'])).sum()),
            fused_winner_action_probability_equal=int((mask&(new_terms['action']==old_terms['action'])).sum()),
            log_term_delta_statistics={k:statistics(v[mask]) for k,v in deltas.items()})
    return dict(all_val=summary(changed),action_eligible=summary(changed&eligible),
        interpretation='exact support/log-term comparisons; diagnostic decomposition, not a learned causal explanation'),old_terms,new_terms,deltas


def ground_truth_rank_diagnostics(ranked,targets,eligible,subsets):
    ranks={}
    for kind in ('verb','noun','action'):
        # Rank1 is best; ties follow original frozen compact class order.
        order=np.argsort(-ranked[kind]['logits'],axis=1,kind='stable')
        inverse=np.argsort(order,axis=1,kind='stable')+1
        values=np.zeros(len(eligible),dtype=np.int64);valid=eligible&(targets[kind]!=IGNORE)
        values[valid]=inverse[np.flatnonzero(valid),targets[kind][valid]];ranks[kind]=values
    summaries={}
    for name,mask in dict(all_action_eligible=eligible,**subsets).items():
        summaries[name]={}
        for kind,values in ranks.items():
            valid=mask&(values>0);selected=values[valid]
            summaries[name][kind]=dict(statistics=statistics(selected),excluded=int(mask.sum()-valid.sum()),
                histogram=dict(rank1=int((selected==1).sum()),rank2_5=int(((selected>=2)&(selected<=5)).sum()),
                    rank6_10=int(((selected>=6)&(selected<=10)).sum()),rank11_20=int(((selected>=11)&(selected<=20)).sum()),rank21_plus=int((selected>=21).sum())))
    return summaries,ranks


def build_soft_fusion_diagnostics(logits,rows,mapping,taxonomy):
    if len(rows)!=len({r['instance_id'] for r in rows}) or any(r['split']!='val' for r in rows):raise ValueError('Soft fusion requires unique VAL rows only')
    candidates=candidate_mapping(mapping,taxonomy)
    if not isinstance(logits,dict) or set(logits)!=set(WEIGHTS):raise ValueError('All three head logits are required')
    ranked={k:rank_scores(logits[k],mapping['heads'][k]) for k in WEIGHTS}
    if any(len(v['logits'])!=len(rows) for v in ranked.values()):raise ValueError('VAL/logit instance counts differ')
    probabilities={k:v['probabilities'] for k,v in ranked.items()}
    fusion=fuse_probabilities(probabilities,candidates)
    # GT is introduced only AFTER all fused scores and winners are fixed.
    targets={k:v.numpy() for k,v in map_targets(rows,mapping).items()};eligible=targets['action']!=IGNORE
    if not eligible.any():raise ValueError('No action-eligible VAL targets for the required metric audit')
    original_metrics={k:head_metrics(ranked[k]['logits'],targets[k],mapping['heads'][k]) for k in WEIGHTS}
    fused_metrics=head_metrics(fusion['scores'],targets['action'],mapping['heads']['action'])
    old=ranked['action']['top5_local'][:,0];new=fusion['top1_local'];truth=targets['action']
    original_correct=eligible&(old==truth);fused_correct=eligible&(new==truth)
    original_gt_top5=(ranked['action']['top5_local']==truth[:,None]).any(axis=1)&eligible
    improved=eligible&~original_correct&fused_correct;harmed=original_correct&~fused_correct
    rescued=eligible&~original_gt_top5&fused_correct
    ranks_summary,ranks=ground_truth_rank_diagnostics(ranked,targets,eligible,dict(wrong_to_correct=improved,correct_to_wrong=harmed,rescued_from_outside_original_top5=rescued))
    contributions,old_terms,new_terms,term_deltas=contribution_diagnostics(probabilities,candidates,old,new,eligible)
    deltas={}
    for name in ('accuracy','macro_f1','top5_accuracy'):
        a,b=original_metrics['action'][name],fused_metrics[name];delta=b-a
        deltas[name]=dict(original=a,fused=b,signed_absolute_change=delta,change_percentage_points=100*delta)
    per_class=[dict(official_action_id=a['official_id'],label=a['label'],support=a['support'],original_f1=a['f1'],fused_f1=b['f1'],signed_change=b['f1']-a['f1'])
        for a,b in zip(original_metrics['action']['per_class'],fused_metrics['per_class'])]
    win_scores=fusion['scores'][np.arange(len(new)),new]
    confidence_values=dict(original_winning_action_probability=old_terms['action'],fused_winning_original_action_probability=new_terms['action'],
        verb_probability_supporting_fused_winner=new_terms['verb'],noun_probability_supporting_fused_winner=new_terms['noun'],fused_total_log_score=win_scores)
    oov=targets['noun']==IGNORE
    report=dict(formula='log(P_action+1e-12)+log(P_verb+1e-12)+log(P_noun+1e-12)',eps=EPS,weights=WEIGHTS.copy(),
        scoreability={k:candidates[k] for k in ('eligible_action_classes','scoreable_action_classes','unscoreable_action_classes','noun_absent_action_classes')},
        original_head_metrics=original_metrics,original_action_metrics=original_metrics['action'],fused_action_metrics=fused_metrics,metric_comparison=deltas,
        soft_fusion_beats_v3_macro_f1=bool(deltas['macro_f1']['signed_absolute_change']>0),change_accounting=change_accounting(old,new,truth),
        top_k_diagnostics=dict(original_top1_wrong_fused_top1_correct=int(improved.sum()),original_top1_correct_fused_top1_wrong=int(harmed.sum()),
            gt_outside_original_top5_fused_top1_correct=int(rescued.sum()),gt_inside_original_top5_fused_top1_correct=int((original_gt_top5&fused_correct).sum()),
            gt_inside_original_top5_and_original_wrong_fused_correct=int((original_gt_top5&improved).sum()),gt_rank_summaries=ranks_summary),
        noun_diagnostics=dict(in_vocab_instances=int((~oov).sum()),oov_instances=int(oov.sum()),oov_coverage=float(oov.mean()),
            in_vocab_coverage=float((~oov).mean()),oov_instance_ids=[r['instance_id'] for i,r in enumerate(rows) if oov[i]],
            fusion_attempted_for_all_oov_instances=True,OTHER_created=False),
        head_contributions=contributions,confidence_score_diagnostics={scope:{name:statistics(values[mask]) for name,values in confidence_values.items()}
            for scope,mask in [('all_val',np.ones(len(rows),dtype=bool)),('action_eligible',eligible)]},
        per_class_f1_changes=per_class,
        largest_positive_f1_changes=sorted((r for r in per_class if r['signed_change']>0),key=lambda r:(-r['signed_change'],r['official_action_id']))[:10],
        largest_negative_f1_changes=sorted((r for r in per_class if r['signed_change']<0),key=lambda r:(r['signed_change'],r['official_action_id']))[:10],
        interpretation='one fixed hypothetical equal-weight full-candidate audit; macro-F1 primary; not an active fusion strategy')
    return report,dict(ranked=ranked,fusion=fusion,candidates=candidates,targets=targets,gt_ranks=ranks,
        original_terms=old_terms,fused_terms=new_terms,log_term_deltas=term_deltas)
