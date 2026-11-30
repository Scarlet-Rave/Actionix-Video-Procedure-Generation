"""Inactive, frozen feature-only best-head adapter. No encoder or sample GT API."""
from contextlib import contextmanager
import gc
from pathlib import Path
import numpy as np
import torch
from integrity import ROOT,read,sha,digest
from annotation_parser import taxonomy as read_taxonomy
from hierarchy_consistency import rank_scores
from soft_probability_fusion import EPS,WEIGHTS,candidate_mapping,fuse_probabilities
import train_frozen_heads_v2 as v2
import train_temporal_heads_v3 as v3
import train_spatiotemporal_heads_v4 as v4
from audit_best_head_soft_fusion import SPECS,validate_selected

FORMAT='CORE_BEST_HEAD_INFERENCE_V1'
LOCK_FILE='BEST_HEAD_INFERENCE_V1_LOCK.json'
SHAPES=dict(verb=(384,),action=(8,384),noun=(8,2,2,384))
SIZES=dict(verb=24,noun=74,action=320)
COVERAGE=dict(taxonomy_action_classes=1380,modeled_direct_action_classes=320,validation_coverage_reference=0.7563698826223876)


def validate_lock(lock):
    if lock.get('format')!=FORMAT or lock.get('active') is not False or lock.get('eps')!=1e-12 or lock.get('weights')!={'action':1.,'verb':1.,'noun':1.} or lock.get('coverage')!=COVERAGE:
        raise ValueError('Frozen feature-only adapter identity/fusion/coverage differs')
    if EPS!=1e-12 or WEIGHTS!={'action':1.,'verb':1.,'noun':1.}:raise ValueError('Existing fixed fusion implementation differs')
    if digest({k:v for k,v in lock.items() if k!='lock_sha256'})!=lock.get('lock_sha256'):raise ValueError('Best-head inference lock SHA mismatch')
    for name,expected in lock['source_files_sha256'].items():
        path=(ROOT/name).resolve()
        if not path.is_relative_to(ROOT.resolve()) or sha(path)!=expected:raise ValueError('Frozen adapter/source changed: '+name)
    for name,expected in lock['input_files_sha256'].items():
        path=(ROOT/name).resolve()
        if not path.is_relative_to(ROOT.resolve()) or sha(path)!=expected:raise ValueError('Frozen checkpoint/cache/map/taxonomy input changed: '+name)
    validate_selected(lock['selected_heads'])


def load_bundle():
    lock=read(ROOT/LOCK_FILE);validate_lock(lock)
    mapping=read(ROOT/'FROZEN_HEADS_CLASS_MAP.json')
    taxonomy=read_taxonomy(ROOT/lock['taxonomy_file'],'fine')
    if {k:len(v['local_to_official']) for k,v in mapping['heads'].items()}!=SIZES or len(taxonomy['actions'])!=1380:raise ValueError('Frozen24/74/320 heads or1380 taxonomy differ')
    for kind in SIZES:
        head=mapping['heads'][kind]
        expected=[taxonomy['actions'][i]['action'] if kind=='action' else taxonomy[kind+'s'][i] for i in head['local_to_official']]
        if head['labels']!=expected:raise ValueError('Classifier labels differ from official taxonomy: '+kind)
    candidates=candidate_mapping(mapping,taxonomy)
    if candidates['scoreable_action_classes']!=320 or candidates['unscoreable_action_classes'] or digest(candidates['pairs'].tolist())!=lock['candidate_taxonomy_sha256']:
        raise ValueError('Exactly320 frozen candidates must remain scoreable')
    return lock,mapping,taxonomy,candidates


def extra_snapshot():
    directories={}
    for name in ('classifier_runs_v4_spatiotemporal','best_head_soft_fusion_audits','object_centric_noun_pilots'):
        root=ROOT/name;files={}
        if root.is_symlink():raise ValueError('Unsafe protected artifact directory')
        if root.exists():
            for path in sorted(root.rglob('*')):
                if path.is_symlink():raise ValueError('Protected artifact symlink rejected')
                if path.is_file():files[path.relative_to(root).as_posix()]=[path.stat().st_size,sha(path)]
        directories[name]=dict(exists=root.exists(),files=files)
    return digest(directories)


@contextmanager
def protected_inputs(lock):
    validate_lock(lock)
    with v4.protected_session(read(ROOT/v4.LOCK_FILE)) as old:
        before=extra_snapshot()
        proof=dict(existing_caches_classifiers_audits_application_sha256=old['sha256'],v4_best_fusion_object_pilot_sha256=before)
        try:yield proof
        finally:
            validate_lock(lock)
            if extra_snapshot()!=before:raise ValueError('Protected V4/fusion/object-pilot artifacts changed during inference')


def choose_device(requested=None):
    if requested not in (None,'cpu','cuda'):raise ValueError('Device must be cpu, cuda or automatic')
    if requested=='cuda' and not torch.cuda.is_available():raise ValueError('CUDA was explicitly requested but is unavailable; no silent fallback')
    return torch.device(requested or ('cuda' if torch.cuda.is_available() else 'cpu'))


def input_tensor(value,kind,device):
    if isinstance(value,np.ndarray):
        if value.dtype!=np.float32:raise ValueError(kind+' requires float32 '+str(SHAPES[kind]))
        value=torch.from_numpy(np.ascontiguousarray(value))
    if not isinstance(value,torch.Tensor) or value.dtype!=torch.float32 or tuple(value.shape)!=SHAPES[kind] or not torch.isfinite(value).all():
        raise ValueError(kind+' requires finite float32 exact shape '+str(SHAPES[kind]))
    # Batch axis only; never flatten, pool, or derive another representation.
    return value.detach().unsqueeze(0).to(device)


def format_prediction(logits,mapping,taxonomy,identity,candidates=None):
    if set(logits)!=set(SIZES):raise ValueError('Three independent head outputs required')
    for kind,size in SIZES.items():
        values=np.asarray(logits[kind])
        if values.shape!=(1,size) or not np.issubdtype(values.dtype,np.floating) or not np.isfinite(values).all():raise ValueError('Incorrect finite head output size: '+kind)
    ranked={k:rank_scores(logits[k],mapping['heads'][k]) for k in SIZES}
    candidates=candidates if candidates is not None else candidate_mapping(mapping,taxonomy)
    if candidates['scoreable_action_classes']!=320 or candidates['unscoreable_action_classes']!=0:raise ValueError('Require all320 candidate scores')
    fused=fuse_probabilities({k:r['probabilities'] for k,r in ranked.items()},candidates)
    def independent(kind):
        head=mapping['heads'][kind];r=ranked[kind]
        top=[dict(official_id=int(head['local_to_official'][j]),label=head['labels'][j],probability=float(r['probabilities'][0,j])) for j in r['top5_local'][0]]
        return dict(**top[0],top5=top)
    def candidate(j):
        official=int(candidates['action_official_ids'][j]);pair=taxonomy['actions'][official];verb=pair['verb_id'];noun=pair['noun_id']
        return dict(official_id=official,label=pair['action'],verb_official_id=verb,verb_label=taxonomy['verbs'][verb],
            noun_official_id=noun,noun_label=taxonomy['nouns'][noun],score=float(fused['scores'][0,j]))
    top=[candidate(int(j)) for j in fused['top5_local'][0]]
    return dict(format=FORMAT,verb=independent('verb'),noun=independent('noun'),raw_action=independent('action'),
        fused_action=dict(**top[0],top5=top),model_identity=identity,coverage=COVERAGE.copy(),
        integrity=dict(training=False,gradients_enabled=False,VideoMAE_executed=False,video_decoding=False,GT_used_for_prediction=False,
            weights_tuned=False,thresholds_used=False,temperature_scaling=False,calibration_fitting=False,confidence_fallback=False,
            input_shapes_verified=True,input_source_provenance_verified=False,
            interpretation='fused score is an unnormalized log score; coverage is descriptive, not a routing rule'))


def load_head(selected,kind,mapping):
    module={'verb':v2,'noun':v4,'action':v3}[kind]
    model,payload=module.load_checkpoint(Path(selected['checkpoint']),kind,selected['identity'],mapping,selected['policy'])
    if payload['epoch']!=selected['selected_epoch']:raise ValueError('Frozen selected epoch changed: '+kind)
    return model


class BestHeadInference:
    """Single-instance feature API. No GT, labels, thresholds or encoder inputs."""
    def __init__(self,device=None):
        self.lock,self.mapping,self.taxonomy,self.candidates=load_bundle()
        self.device=choose_device(device);self._models={};self._closed=False
        try:
            with protected_inputs(self.lock),torch.random.fork_rng(devices=[]):
                for kind in ('verb','noun','action'):
                    model=load_head(self.lock['selected_heads'][kind],kind,self.mapping)
                    self._models[kind]=model.requires_grad_(False).eval().to(self.device)
        except Exception:
            self.close();raise

    def predict(self,verb_feature,action_feature,noun_feature):
        if self._closed:raise ValueError('Best-head adapter is closed')
        inputs={k:input_tensor(value,k,self.device) for k,value in dict(verb=verb_feature,action=action_feature,noun=noun_feature).items()}
        with protected_inputs(self.lock) as proof,v3.math_attention(),torch.inference_mode(),torch.autocast(device_type=self.device.type,enabled=False):
            logits={}
            for kind in ('verb','noun','action'):
                logits[kind]=self._models[kind].eval()(inputs[kind]).cpu().numpy()
            identity=dict(format=FORMAT,input_lock_sha256=sha(ROOT/LOCK_FILE),device=str(self.device),
                heads={k:{n:v[n] for n in ('version','checkpoint','checkpoint_sha256','selected_epoch')} for k,v in self.lock['selected_heads'].items()},
                class_map_sha256=self.lock['class_map_sha256'],taxonomy_sha256=self.lock['taxonomy_sha256'],
                feature_cache_identities=self.lock['feature_cache_identities'],fusion=dict(eps=EPS,weights=WEIGHTS.copy(),candidate_classes=320),code_sha256=self.lock['adapter_code_sha256'])
            result=format_prediction(logits,self.mapping,self.taxonomy,identity,self.candidates)
        result['integrity'].update(protected_artifacts_before_after_verified=True,protected_artifacts=proof,reference_cache_identities_verified=True,files_written=False)
        return result

    def close(self):
        self._models={};self._closed=True;gc.collect()
        if getattr(self,'device',torch.device('cpu')).type=='cuda':torch.cuda.empty_cache()

    def __enter__(self):return self
    def __exit__(self,*args):self.close()
