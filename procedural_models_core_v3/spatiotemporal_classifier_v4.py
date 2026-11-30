"""V3-comparable independent heads over frozen T,H,W tokens; no video path."""
import torch
from torch import nn
from temporal_classifier_v3 import make_loader, head_loss


def spatial_tokens(features):
    if (features.ndim != 5 or tuple(features.shape[1:]) != (8, 2, 2, 384)
            or features.dtype != torch.float32 or not torch.isfinite(features).all()):
        raise ValueError('V4 requires finite float32 [B,8,2,2,384] features')
    # Contiguous logical order is T-major, H, W, D. Never pool or merge D.
    return features.reshape(features.shape[0], 32, 384)


class SpatiotemporalHead(nn.Module):
    def __init__(self, output_classes):
        super().__init__()
        self.projection = nn.Sequential(nn.LayerNorm(384), nn.Linear(384,256), nn.GELU(), nn.Dropout(.2))
        self.cls = nn.Parameter(torch.zeros(1,1,256))
        self.positions = nn.Parameter(torch.zeros(1,33,256))
        layer = nn.TransformerEncoderLayer(256,4,512,.2,batch_first=True)
        self.encoder = nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.norm = nn.LayerNorm(256)
        self.classifier = nn.Linear(256,output_classes)
        nn.init.normal_(self.cls,std=.02)
        nn.init.normal_(self.positions,std=.02)
        for block in self.encoder.layers:
            nn.init.xavier_uniform_(block.self_attn.in_proj_weight)
            nn.init.xavier_uniform_(block.self_attn.out_proj.weight)
            nn.init.xavier_uniform_(block.linear1.weight)
            nn.init.xavier_uniform_(block.linear2.weight)

    def forward(self, features):
        tokens = self.projection(spatial_tokens(features))
        tokens = torch.cat((self.cls.expand(len(tokens),-1,-1),tokens),dim=1) + self.positions
        return self.classifier(self.norm(self.encoder(tokens))[:,0])


def compare_baselines(metrics, baselines):
    """Fixed denominators/vocabularies; raw heads only, never fusion as baseline."""
    report = {}
    for kind in ('verb','noun','action'):
        current = metrics[kind]
        best_version = 'v2' if kind == 'verb' else 'v3'
        comparisons = {}
        for version in sorted({'v3',best_version}):
            previous = baselines[version][kind]
            for name in ('evaluated_instances','coverage','macro_f1_class_scope'):
                if previous[name] != current[name]:
                    raise ValueError('V4 baseline metric denominator/convention differs: '+kind)
            old = {r['official_id']:r for r in previous['per_class']}
            new = {r['official_id']:r for r in current['per_class']}
            if old.keys() != new.keys() or any(old[i]['support'] != new[i]['support'] for i in new):
                raise ValueError('V4 baseline official mapping/support differs: '+kind)
            names = ('accuracy','macro_f1','top5_accuracy','coverage','evaluated_instances')
            if kind == 'noun': names += ('oov_val_count','oov_val_fraction')
            deltas = {}
            for name in names:
                a,b = previous[name],current[name]
                delta = b-a if a is not None and b is not None else None
                deltas[name] = dict(baseline=a,v4=b,signed_absolute_change=delta,
                    change_percentage_points=100*delta if delta is not None and name not in ('evaluated_instances','oov_val_count') else None)
            per_class = [dict(official_id=i,label=new[i]['label'],support=new[i]['support'],
                baseline_f1=old[i]['f1'],v4_f1=new[i]['f1'],signed_absolute_change=new[i]['f1']-old[i]['f1'],
                change_percentage_points=100*(new[i]['f1']-old[i]['f1'])) for i in sorted(new)]
            comparisons[version] = dict(metrics=deltas,per_class_f1=per_class)
        changes = comparisons['v3']['per_class_f1']
        report[kind] = dict(against_v3=comparisons['v3'],best_previous_head=best_version,
            against_best_previous_head=comparisons[best_version],
            beats_v3_macro_f1=current['macro_f1']>baselines['v3'][kind]['macro_f1'],
            beats_best_previous_head_macro_f1=current['macro_f1']>baselines[best_version][kind]['macro_f1'],
            largest_positive_f1_changes_vs_v3=sorted((r for r in changes if r['signed_absolute_change']>0),key=lambda r:(-r['signed_absolute_change'],r['official_id']))[:10],
            largest_negative_f1_changes_vs_v3=sorted((r for r in changes if r['signed_absolute_change']<0),key=lambda r:(r['signed_absolute_change'],r['official_id']))[:10])
    return report
