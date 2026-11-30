"""Independent cached-token classifiers; no video/encoder or inference routing."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from frozen_classifier import IGNORE


class TemporalHead(nn.Module):
    def __init__(self, output_classes):
        super().__init__()
        self.projection = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, 256), nn.GELU(), nn.Dropout(.2))
        self.cls = nn.Parameter(torch.zeros(1, 1, 256))
        self.positions = nn.Parameter(torch.zeros(1, 9, 256))
        layer = nn.TransformerEncoderLayer(256, 4, 512, .2, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(256)
        self.classifier = nn.Linear(256, output_classes)
        nn.init.normal_(self.cls, std=.02)
        nn.init.normal_(self.positions, std=.02)
        # TransformerEncoder clones a layer; initialize the two layers separately.
        for block in self.encoder.layers:
            nn.init.xavier_uniform_(block.self_attn.in_proj_weight)
            nn.init.xavier_uniform_(block.self_attn.out_proj.weight)
            nn.init.xavier_uniform_(block.linear1.weight)
            nn.init.xavier_uniform_(block.linear2.weight)

    def forward(self, features):
        if features.ndim != 3 or tuple(features.shape[1:]) != (8, 384) or features.dtype != torch.float32 or not torch.isfinite(features).all():
            raise ValueError('V3 requires finite float32 [B,8,384] temporal features')
        tokens = self.projection(features)
        tokens = torch.cat((self.cls.expand(len(tokens), -1, -1), tokens), dim=1) + self.positions
        return self.classifier(self.norm(self.encoder(tokens))[:, 0])


def make_loader(train, kind, mapping, policy, smoke=False):
    if kind not in ('verb', 'noun', 'action') or any(r['split'] != 'train' for r in train['rows']):
        raise ValueError('V3 optimization pool must be TRAIN only')
    y = train['targets'][kind]
    valid = y != IGNORE
    if kind != 'action' and not bool(valid.all()):
        raise ValueError('TRAIN verb/noun targets unexpectedly OOV')
    labels = y[valid]
    head = mapping['heads'][kind]
    if labels.dtype != torch.long or (labels < 0).any() or (labels >= len(head['local_to_official'])).any():
        raise ValueError('Invalid V3 compact TRAIN labels')
    if torch.bincount(labels, minlength=len(head['local_to_official'])).tolist() != head['train_counts']:
        raise ValueError('V3 TRAIN support differs from locked mapping')
    x = train['features'][valid]
    total = len(labels)
    if smoke:
        x = x[:policy['smoke']['train_instances_per_head']]
        labels = labels[:len(x)]
    loader = DataLoader(TensorDataset(x, labels), shuffle=True, num_workers=0,
        batch_size=policy['smoke']['batch_size'] if smoke else policy['batch_size'],
        generator=torch.Generator().manual_seed(policy['seed']))
    return loader, dict(eligible_train_pool=total, draws_per_epoch=len(labels), sampling='standard seeded shuffle; no balanced sampler')


def head_loss(scores, targets, kind, mapping, split='train'):
    if split != 'train' or kind not in ('verb', 'noun', 'action'):
        raise ValueError('V3 weighted optimization is TRAIN only')
    if targets.dtype != torch.long or targets.shape != (len(scores),):
        raise ValueError('Invalid V3 target layout')
    valid = targets != IGNORE
    if kind != 'action' and not bool(valid.all()):
        raise ValueError('TRAIN verb/noun cannot be masked')
    if ((targets[valid] < 0) | (targets[valid] >= scores.shape[1])).any():
        raise ValueError('Target outside locked mapping')
    weights = torch.tensor(mapping['heads'][kind]['class_weights'], dtype=torch.float32, device=scores.device)
    return F.cross_entropy(scores[valid], targets[valid], weight=weights) if valid.any() else scores.sum() * 0


def compare_baselines(metrics, baselines):
    result = {}
    for kind in ('verb', 'noun', 'action'):
        current = metrics[kind]
        comparisons = {}
        for version in ('v1', 'v2'):
            previous = baselines[version][kind]
            for name in ('evaluated_instances', 'coverage', 'macro_f1_class_scope'):
                if previous[name] != current[name]:
                    raise ValueError('Baseline/V3 metric denominator or convention differs: ' + kind)
            old = {r['official_id']: r for r in previous['per_class']}
            new = {r['official_id']: r for r in current['per_class']}
            if old.keys() != new.keys() or any(old[i]['support'] != new[i]['support'] for i in new):
                raise ValueError('Baseline/V3 class mapping or supports differ')
            names = ('accuracy', 'macro_f1', 'top5_accuracy', 'coverage', 'evaluated_instances')
            if kind == 'noun': names += ('oov_val_count', 'oov_val_fraction')
            deltas = {}
            for name in names:
                a, b = previous[name], current[name]
                delta = b - a if a is not None and b is not None else None
                deltas[name] = dict(baseline=a, v3=b, signed_absolute_change=delta,
                    change_percentage_points=100 * delta if delta is not None and name not in ('evaluated_instances', 'oov_val_count') else None)
            comparisons[version] = dict(metrics=deltas, per_class_f1=[dict(official_id=i,
                baseline=old[i]['f1'], v3=new[i]['f1'], signed_absolute_change=new[i]['f1']-old[i]['f1'],
                change_percentage_points=100*(new[i]['f1']-old[i]['f1'])) for i in sorted(new)])
        best = 'v1' if kind == 'action' else 'v2'
        result[kind] = dict(against_v1=comparisons['v1'], against_v2=comparisons['v2'],
            best_baseline=best, against_best_baseline=comparisons[best],
            beats_best_baseline_macro_f1=current['macro_f1'] > baselines[best][kind]['macro_f1'])
    return result
