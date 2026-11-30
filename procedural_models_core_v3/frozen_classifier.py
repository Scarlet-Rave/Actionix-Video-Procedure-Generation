"""Frozen-feature compact multi-task classifier. No encoder/video dependency."""
from collections import Counter
import random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from integrity import digest

IGNORE = -100


def seed_everything(seed=42):
    import os
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False


def class_weights(counts,clip=(0.25,4.0)):
    values=np.asarray(counts,dtype=np.float64)
    if values.ndim!=1 or not len(values) or not np.isfinite(values).all() or (values<=0).any():
        raise ValueError('Weights require positive TRAIN counts for every output class')
    weights=1/np.sqrt(values);weights/=weights.mean()
    return np.clip(weights,*clip).tolist()


def build_class_map(rows,taxonomy):
    train=[r for r in rows if r['split']=='train']
    if not train:raise ValueError('TRAIN rows required; VAL cannot create mappings')
    heads={}
    for kind in ('verb','noun','action'):
        counts=Counter(r[kind+'_id'] for r in train)
        ids=list(range(24)) if kind=='verb' else sorted(i for i,n in counts.items() if kind!='action' or n>=5)
        if not ids or any(counts[i]==0 for i in ids):raise ValueError('Missing required TRAIN head classes: '+kind)
        names=[taxonomy['actions'][i]['action'] if kind=='action' else taxonomy[kind+'s'][i] for i in ids]
        support=[counts[i] for i in ids]
        heads[kind]=dict(local_to_official=ids,labels=names,train_counts=support,class_weights=class_weights(support))
    return dict(format='CORE_V3_COMPACT_MULTITASK_MAP_V1',derivation='TRAIN only; sorted official IDs; no OTHER class',
        action_min_train_instances=5,weight_policy='inverse sqrt; mean-one before clipping to [0.25,4.0]',
        train_instance_count=len(train),train_instances_sha256=digest([
            [r['instance_id'],r['verb_id'],r['noun_id'],r['action_id']] for r in train]),heads=heads)


def map_targets(rows,class_map):
    inverse={k:{official:local for local,official in enumerate(v['local_to_official'])} for k,v in class_map['heads'].items()}
    targets={k:torch.tensor([inverse[k].get(r[k+'_id'],IGNORE) for r in rows],dtype=torch.long) for k in inverse}
    if any(r['split']=='train' and (targets['verb'][i]<0 or targets['noun'][i]<0) for i,r in enumerate(rows)):
        raise ValueError('TRAIN verb/noun unexpectedly OOV')
    return targets


class FrozenFeatureClassifier(nn.Module):
    def __init__(self,class_map):
        super().__init__()
        self.shared=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,256),nn.GELU(),nn.Dropout(0.2))
        self.heads=nn.ModuleDict({k:nn.Linear(256,len(v['local_to_official'])) for k,v in class_map['heads'].items()})

    def forward(self,features):
        if features.ndim!=2 or features.shape[1]!=384 or features.dtype!=torch.float32 or not torch.isfinite(features).all():
            raise ValueError('Classifier requires finite float32 [B,384] cached features')
        hidden=self.shared(features)
        return {k:head(hidden) for k,head in self.heads.items()}


def masked_multitask_loss(logits,targets,weights,split='train'):
    if split!='train':raise ValueError('Only TRAIN may construct optimization loss')
    terms={}
    for kind,values in logits.items():
        labels=targets[kind]
        if labels.dtype!=torch.long or labels.shape!=(len(values),):raise ValueError('Head target layout differs')
        if kind!='action' and (labels<0).any():raise ValueError('All TRAIN samples must train verb/noun heads')
        if ((labels!=IGNORE)&((labels<0)|(labels>=values.shape[1]))).any():raise ValueError('Head target out of range')
        valid=labels!=IGNORE
        terms[kind]=F.cross_entropy(values[valid],labels[valid],weight=weights[kind]) if valid.any() else values.sum()*0
    return sum(terms.values()),terms


def head_metrics(scores,targets,head):
    scores=np.asarray(scores);targets=np.asarray(targets)
    size=len(head['local_to_official']);valid=targets!=IGNORE
    if scores.shape!=(len(targets),size) or not np.isfinite(scores).all():raise ValueError('Invalid evaluation logits')
    if ((targets[valid]<0)|(targets[valid]>=size)).any():raise ValueError('Evaluation target outside compact mapping')
    truth=targets[valid].astype(np.int64);prediction=scores[valid].argmax(axis=1)
    matrix=np.zeros((size,size),dtype=np.int64)
    np.add.at(matrix,(truth,prediction),1)
    tp=matrix.diagonal();support=matrix.sum(axis=1);predicted=matrix.sum(axis=0)
    precision=np.divide(tp,predicted,out=np.zeros(size,dtype=float),where=predicted!=0)
    recall=np.divide(tp,support,out=np.zeros(size,dtype=float),where=support!=0)
    f1=np.divide(2*precision*recall,precision+recall,out=np.zeros(size,dtype=float),where=precision+recall!=0)
    names=head['labels'];official=head['local_to_official'];n=len(truth)
    top=np.argsort(-scores[valid],axis=1,kind='stable')[:,:min(5,size)]
    confusions=[dict(true_official_id=official[i],predicted_official_id=official[j],instances=int(matrix[i,j]))
        for i,j in zip(*np.nonzero(matrix)) if i!=j]
    confusions.sort(key=lambda v:(-v['instances'],v['true_official_id'],v['predicted_official_id']))
    return dict(evaluated_instances=n,excluded_oov_or_ineligible_instances=int((~valid).sum()),
        coverage=n/len(targets) if len(targets) else None,accuracy=float(tp.sum()/n) if n else None,
        macro_f1=float(f1.mean()) if n else None,
        macro_f1_class_scope='fixed head vocabulary; zero-support classes contribute zero',
        macro_f1_val_supported=float(f1[support>0].mean()) if n else None,
        top5_accuracy=float((top==truth[:,None]).any(axis=1).mean()) if n else None,
        confusion_summary=dict(correct=int(tp.sum()),incorrect=int(n-tp.sum()),top20=confusions[:20]),
        per_class=[dict(local_id=i,official_id=official[i],label=names[i],support=int(support[i]),predicted=int(predicted[i]),
            precision=float(precision[i]),recall=float(recall[i]),f1=float(f1[i])) for i in range(size)])


def evaluation_metrics(logits,targets,class_map):
    scores={k:v.detach().cpu().numpy() if isinstance(v,torch.Tensor) else np.asarray(v) for k,v in logits.items()}
    y={k:v.detach().cpu().numpy() if isinstance(v,torch.Tensor) else np.asarray(v) for k,v in targets.items()}
    report={k:head_metrics(scores[k],y[k],class_map['heads'][k]) for k in ('verb','noun','action')}
    total=len(y['verb']);unavailable=y['action']==IGNORE;pair_supported=unavailable&(y['noun']!=IGNORE)&(y['verb']!=IGNORE)
    pair_correct=(scores['verb'].argmax(axis=1)==y['verb'])&(scores['noun'].argmax(axis=1)==y['noun'])
    report['noun']['oov_val_count']=int((y['noun']==IGNORE).sum())
    report['hierarchical_fallback']=dict(exact_eligible_action_unavailable=int(unavailable.sum()),
        supported_verb_noun_fallback_instances=int(pair_supported.sum()),
        coverage_of_unavailable=float(pair_supported.sum()/unavailable.sum()) if unavailable.any() else None,
        coverage_of_all_instances=float(pair_supported.sum()/total) if total else None,
        verb_noun_joint_accuracy=float(pair_correct[pair_supported].mean()) if pair_supported.any() else None,
        definition='GT-eligibility coverage diagnostic only; no GT-driven inference routing or fake OTHER action')
    values=[report[k]['macro_f1'] for k in ('verb','noun','action')]
    report['macro_f1_composite']=sum(values)/3 if all(v is not None for v in values) else None
    return report
