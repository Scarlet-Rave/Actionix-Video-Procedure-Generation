"""Independent V2 heads and TRAIN-only sampling; no encoder or shared trunk."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader,TensorDataset,WeightedRandomSampler


class IndependentHead(nn.Module):
    def __init__(self,output_classes):
        super().__init__()
        self.branch=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,256),nn.GELU(),nn.Dropout(.2),nn.Linear(256,output_classes))

    def forward(self,features):
        if features.ndim!=2 or features.shape[1]!=384 or features.dtype!=torch.float32 or not torch.isfinite(features).all():
            raise ValueError('V2 head requires finite float32 [B,384] cached features')
        return self.branch(features)


def eligible_pool(train_data,kind,mapping):
    if kind not in ('verb','noun','action'):raise ValueError('Unknown V2 head')
    if any(row['split']!='train' for row in train_data['rows']):raise ValueError('Only TRAIN may construct a sampler/optimization pool')
    targets=train_data['targets'][kind]
    valid=targets>=0
    if kind!='action' and not bool(valid.all()):raise ValueError('All TRAIN verb/noun targets must remain supported')
    size=len(mapping['heads'][kind]['local_to_official'])
    labels=targets[valid]
    if labels.dtype!=torch.long or not len(labels) or (labels>=size).any():raise ValueError('Invalid compact TRAIN labels')
    counts=torch.bincount(labels,minlength=size).tolist()
    if counts!=mapping['heads'][kind]['train_counts']:raise ValueError('Sampler/weight counts differ from frozen TRAIN mapping')
    return train_data['features'][valid],labels


def action_sample_weights(targets,train_class_counts):
    counts=torch.tensor(train_class_counts,dtype=torch.float64)
    if (counts<=0).any() or not torch.isfinite(counts).all():raise ValueError('Action frequencies must be positive TRAIN counts')
    if targets.dtype!=torch.long or (targets<0).any() or (targets>=len(counts)).any():raise ValueError('Only eligible action targets may be sampled')
    return counts[targets].rsqrt()


def make_loader(train_data,kind,mapping,policy,smoke=False):
    x,y=eligible_pool(train_data,kind,mapping)
    total_eligible=len(y)
    if smoke:x=x[:policy['smoke']['train_instances_per_head']];y=y[:len(x)]
    batch=policy['smoke']['batch_size'] if smoke else policy['batch_size']
    generator=torch.Generator().manual_seed(policy['seed'])
    dataset=TensorDataset(x,y)
    if kind=='action':
        weights=action_sample_weights(y,mapping['heads'][kind]['train_counts'])
        sampler=WeightedRandomSampler(weights,num_samples=len(y),replacement=True,generator=generator)
        loader=DataLoader(dataset,batch_size=batch,sampler=sampler,shuffle=False,num_workers=0,
            generator=torch.Generator().manual_seed(policy['seed']))
    else:
        loader=DataLoader(dataset,batch_size=batch,shuffle=True,generator=generator,num_workers=0)
    return loader,dict(eligible_train_pool=total_eligible,draws_per_epoch=len(y),
        sampling='replacement, per-sample 1/sqrt(full TRAIN class frequency)' if kind=='action' else 'standard seeded shuffle')


def head_loss(scores,targets,kind,mapping,split='train'):
    if split!='train':raise ValueError('V2 optimization loss is TRAIN-only')
    if targets.dtype!=torch.long or targets.shape!=(len(scores),) or (targets<0).any():raise ValueError('V2 loss requires unmasked eligible targets')
    if kind not in ('verb','noun','action'):raise ValueError('Unknown V2 head')
    # Action balancing occurs exclusively in the sampler. Never combine it with
    # the V1 action class weights which remain in the unchanged class-map file.
    weights=None if kind=='action' else torch.tensor(mapping['heads'][kind]['class_weights'],dtype=torch.float32,device=scores.device)
    return F.cross_entropy(scores,targets,weight=weights)


def compare_to_v1(metrics,baseline):
    comparison={}
    for kind in ('verb','noun','action'):
        current=metrics[kind];previous=baseline[kind]
        names=('accuracy','macro_f1','top5_accuracy','coverage')+(('oov_val_count',) if kind=='noun' else ())
        deltas={}
        for name in names:
            a,b=previous[name],current[name]
            change=b-a if a is not None and b is not None else None
            deltas[name]=dict(v1=a,v2=b,signed_absolute_change=change,
                absolute_difference=abs(change) if change is not None else None,
                change_percentage_points=100*change if change is not None and name!='oov_val_count' else None)
        if current['evaluated_instances']!=previous['evaluated_instances'] or current['coverage']!=previous['coverage']:
            raise ValueError('V1/V2 metric denominators differ: '+kind)
        if current['macro_f1_class_scope']!=previous['macro_f1_class_scope']:
            raise ValueError('V1/V2 macro-F1 conventions differ')
        old_classes={p['official_id']:p for p in previous['per_class']}
        new_classes={p['official_id']:p for p in current['per_class']}
        if set(old_classes)!=set(new_classes):raise ValueError('V1/V2 official class mappings differ')
        class_deltas=[]
        for official_id in sorted(new_classes):
            a,b=old_classes[official_id],new_classes[official_id]
            if a['support']!=b['support']:raise ValueError('V1/V2 per-class supports differ')
            change=b['f1']-a['f1']
            class_deltas.append(dict(official_id=official_id,label=b['label'],support=b['support'],
                v1_f1=a['f1'],v2_f1=b['f1'],signed_absolute_change=change,
                absolute_difference=abs(change),change_percentage_points=100*change))
        comparison[kind]=dict(metrics=deltas,per_class_f1=class_deltas,
            beats_v1_macro_f1=current['macro_f1']>previous['macro_f1'])
    return comparison
