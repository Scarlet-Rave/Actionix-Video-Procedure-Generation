"""Manual cached-temporal V3 heads. Evaluation writes only JSON to stdout."""
import argparse
from collections import Counter
from contextlib import contextmanager, ExitStack
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import uuid
import numpy as np
import torch
from integrity import ROOT, read, sha, digest
import feature_extraction as storage
import temporal_feature_full as full
from temporal_feature_pilot import protected_sha
from label_audit import split_integrity
from frozen_classifier import seed_everything, map_targets, head_metrics, class_weights
from train_frozen_heads import _atomic_checkpoint, checkpoint_selection
from temporal_classifier_v3 import TemporalHead, make_loader, head_loss, compare_baselines

FORMAT = 'CORE_V3_TEMPORAL_INDEPENDENT_HEADS_V3'
CACHE_FORMAT = 'CORE_V3_TEMPORAL_VIDEOMAE_FULL_V1'
POLICY_FILE = 'TEMPORAL_HEADS_V3_POLICY.json'
LOCK_FILE = 'TEMPORAL_HEADS_V3_INPUT_LOCK.json'
MAP_FILE = 'FROZEN_HEADS_CLASS_MAP.json'
CACHE = ROOT / 'feature_caches/videomae_temporal_full'
OUTPUT_ROOT = ROOT / 'classifier_runs_v3_temporal'
KINDS = ('verb', 'noun', 'action')
COUNTS = {'train':8417, 'val':3493}
PROTECTED_DIRS = ('feature_caches', 'classifier_runs', 'classifier_runs_v2')


def validate_lock(lock):
    if lock.get('format') != 'CORE_V3_TEMPORAL_HEADS_INPUT_LOCK_V1':
        raise ValueError('Invalid V3 frozen input lock')
    implementation = read(ROOT/'IMPLEMENTATION_LOCK.json')['files_sha256']
    for name in (LOCK_FILE, POLICY_FILE, 'temporal_classifier_v3.py', 'train_temporal_heads_v3.py'):
        if implementation.get(name) != sha(ROOT/name):
            raise ValueError('V3 implementation lock mismatch: ' + name)
    for name, expected in lock['protected_files_sha256'].items():
        if sha(ROOT / name) != expected:
            raise ValueError('Protected V1/V2/Core artifact changed: ' + name)
    for name, expected in lock['temporal_files_sha256'].items():
        if sha(CACHE / name) != expected:
            raise ValueError('Frozen temporal manifest/plan changed: ' + name)
    return lock


@contextmanager
def read_lock(path):
    handle = path.open('rb'); locked = False
    try:
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBRLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
        locked = True
        yield path.resolve(), handle
    finally:
        if locked:
            handle.seek(0)
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def protected_snapshot(lock, readers=()):
    files = {}
    for name in PROTECTED_DIRS:
        root = ROOT / name
        if not root.is_dir() or root.is_symlink():
            raise ValueError('Missing/unsafe protected directory: ' + name)
        for path in sorted(root.rglob('*')):
            if path.is_symlink(): raise ValueError('Protected symlink rejected: ' + str(path))
            if path.is_file():
                reader = next((r for r in readers if r[0] == path.resolve()), None)
                files[path.relative_to(ROOT).as_posix()] = [path.stat().st_size, protected_sha(path, reader)]
    for name in lock['protected_files_sha256']:
        files[name] = [ (ROOT / name).stat().st_size, sha(ROOT / name)]
    return dict(files=files, sha256=digest(files))


@contextmanager
def protected_session(lock):
    validate_lock(lock)
    with ExitStack() as stack:
        readers = []
        for name in ('videomae_full', 'videomae_pilot', 'videomae_temporal_pilot', 'videomae_temporal_full'):
            path = ROOT / 'feature_caches' / name / 'FULL_EXTRACTION.lock'
            if path.exists(): readers.append(stack.enter_context(read_lock(path)))
        before = protected_snapshot(lock, readers)
        try:
            yield before
        finally:
            validate_lock(lock)
            if protected_snapshot(lock, readers) != before:
                raise ValueError('Protected feature caches or V1/V2 files changed during V3 operation')


def validate_mapping(rows, mapping):
    train = [r for r in rows if r['split'] == 'train']
    if mapping['train_instance_count'] != len(train) or mapping['train_instances_sha256'] != digest([
        [r['instance_id'],r['verb_id'],r['noun_id'],r['action_id']] for r in train]):
        raise ValueError('V3 TRAIN identities differ from locked mapping')
    for kind in KINDS:
        counts = Counter(r[kind+'_id'] for r in train)
        ids = list(range(24)) if kind == 'verb' else sorted(i for i,n in counts.items() if kind != 'action' or n >= 5)
        head = mapping['heads'][kind]
        supports = [counts[i] for i in ids]
        if head['local_to_official'] != ids or head['train_counts'] != supports or head['class_weights'] != class_weights(supports):
            raise ValueError('V3 mappings/weights must be derived from TRAIN only: ' + kind)


def load_data(lock):
    """Validate the pinned temporal artifact only; never load original vectors."""
    policy = read(ROOT / POLICY_FILE)
    if policy != lock['policy'] or policy['active']:
        raise ValueError('V3 frozen training policy changed')
    mapping = read(ROOT / MAP_FILE)
    if {k:len(mapping['heads'][k]['local_to_official']) for k in KINDS} != policy['head_sizes']:
        raise ValueError('V3 locked 24/74/320 head sizes differ')
    manifest = read(CACHE / 'TEMPORAL_FULL_MANIFEST.json')
    checksum = read(CACHE / 'TEMPORAL_FULL_MANIFEST.sha256.json')
    plan = read(CACHE / 'TEMPORAL_FULL_PLAN.json')
    if manifest['format'] != CACHE_FORMAT or manifest['cache_version'] != '1.0.0' or manifest['status'] != 'COMPLETE' or manifest['counts'] != COUNTS or manifest['total_instances'] != sum(COUNTS.values()) or manifest['shape'] != [8,384] or manifest['dtype'] != 'float32':
        raise ValueError('V3 requires complete11910-entry temporal V1 cache')
    if digest({k:v for k,v in manifest.items() if k != 'artifact_sha256'}) != manifest['artifact_sha256'] or checksum != dict(file='TEMPORAL_FULL_MANIFEST.json', sha256=sha(CACHE/'TEMPORAL_FULL_MANIFEST.json'), artifact_sha256=manifest['artifact_sha256']):
        raise ValueError('Temporal frozen manifest SHA mismatch')
    if digest({k:v for k,v in plan.items() if k != 'plan_sha256'}) != plan['plan_sha256'] or manifest['plan_sha256'] != plan['plan_sha256']:
        raise ValueError('Temporal plan SHA mismatch')
    rows = read(ROOT/'LOCAL_DATA_MANIFEST.json')['fine_instances']
    if {s:sum(r['split']==s for r in rows) for s in COUNTS} != COUNTS or len(rows) != sum(COUNTS.values()):
        raise ValueError('Registered TRAIN/VAL counts differ')
    if plan['instances'] != [dict(instance_id=r['instance_id'], split=r['split']) for r in rows]:
        raise ValueError('Temporal source ownership/order differs from registered baseline plan')
    integrity = split_integrity(rows)
    validate_mapping(rows, mapping)
    inventory = full.cache_inventory(CACHE, rows)
    if inventory['observed_entry_counts'] != COUNTS or inventory['unexpected_cache_entries'] or inventory['incomplete_transactions']:
        raise ValueError('Missing/unexpected/incomplete temporal cache entries')
    if len(manifest['instances']) != len(rows): raise ValueError('Frozen temporal manifest entries missing')
    arrays = {s:[] for s in COUNTS}; selected = {s:[] for s in COUNTS}
    for row, record in zip(rows, manifest['instances']):
        directory = full.safe_entry(CACHE, row)
        if {p.name for p in directory.iterdir()} != full.ENTRY_FILES or any(p.is_symlink() or not p.is_file() for p in directory.iterdir()):
            raise ValueError('Unexpected temporal payload: ' + row['instance_id'])
        if full.artifact_record(CACHE,row) != record:
            raise ValueError('Temporal entry differs from frozen artifact: ' + row['instance_id'])
        commit = read(directory/'COMPLETED.json')
        if commit['format'] != CACHE_FORMAT or commit['instance_id'] != row['instance_id']:
            raise ValueError('Invalid temporal completion record')
        for name, expected in record['files_sha256'].items():
            if name not in ('feature.npy','same_pass_mean.npy','metadata.json') or sha(directory/name) != expected:
                raise ValueError('Temporal payload SHA mismatch: ' + row['instance_id'])
        if set(record['files_sha256']) != {'feature.npy','same_pass_mean.npy','metadata.json'}:
            raise ValueError('Incomplete temporal commit hashes')
        meta = read(directory/'metadata.json')
        if meta['instance'] != row or meta['format'] != CACHE_FORMAT or meta['plan_sha256'] != plan['plan_sha256'] or meta['feature_shape'] != [8,384] or meta['dtype'] != 'float32' or meta['geometry'] != manifest['geometry']:
            raise ValueError('Temporal labels/split/provenance/geometry mismatch: ' + row['instance_id'])
        expected_checks = {'temporal_mean_vs_verified_baseline','same_pass_mean_vs_verified_baseline','temporal_mean_vs_same_pass_mean'}
        if set(meta['reconstruction']) != expected_checks or not all(v.get('passed') is True for v in meta['reconstruction'].values()):
            raise ValueError('Temporal baseline reconstruction did not pass')
        feature = np.load(directory/'feature.npy', allow_pickle=False)
        if feature.shape != (8,384) or feature.dtype != np.float32 or not np.isfinite(feature).all():
            raise ValueError('Expected finite float32[8,384]: ' + row['instance_id'])
        arrays[row['split']].append(feature); selected[row['split']].append(row)
    data = {s:dict(features=torch.from_numpy(np.stack(arrays[s])), rows=selected[s], targets=map_targets(selected[s],mapping)) for s in COUNTS}
    identity = dict(format=FORMAT, temporal_cache_format=CACHE_FORMAT, temporal_artifact_sha256=manifest['artifact_sha256'],
        temporal_manifest_sha256=checksum['sha256'], input_lock_sha256=sha(ROOT/LOCK_FILE), policy_sha256=sha(ROOT/POLICY_FILE),
        class_map_sha256=sha(ROOT/MAP_FILE), no_leakage=integrity['no_leakage'],
        code_sha256={n:sha(ROOT/n) for n in ('temporal_classifier_v3.py','train_temporal_heads_v3.py')})
    return policy, mapping, data, identity


def evaluate_head(model, val, kind, mapping, device, batch_size, limit=None):
    model.eval(); scores=[]; n=min(len(val['features']),limit) if limit else len(val['features'])
    with torch.inference_mode():
        for lo in range(0,n,batch_size): scores.append(model(val['features'][lo:min(lo+batch_size,n)].to(device)).cpu())
    targets=val['targets'][kind][:n]
    result=head_metrics(torch.cat(scores).numpy(),targets.numpy(),mapping['heads'][kind])
    if kind=='noun':
        result['oov_val_count']=int((targets<0).sum()); result['oov_val_fraction']=result['oov_val_count']/n
        result['oov_instances']=[dict(instance_id=r['instance_id'],official_noun_id=r['noun_id'],status='OOV_TRAIN_UNSEEN') for i,r in enumerate(val['rows'][:n]) if targets[i]<0]
    if kind=='action': result['eligible_val_coverage']=result['coverage']
    return result


def save_checkpoint(path, model, kind, identity, mapping, policy, smoke, epoch, score):
    _atomic_checkpoint(path,dict(format=FORMAT,kind=kind,run_kind='smoke' if smoke else 'train',identity=identity,
        mapping=mapping['heads'][kind],policy=policy,epoch=epoch,validation_macro_f1=score,
        model_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}))


def load_checkpoint(path, kind, identity, mapping, policy, allow_smoke=False):
    value=torch.load(path,map_location='cpu',weights_only=True)
    if any(value.get(k)!=v for k,v in dict(format=FORMAT,kind=kind,identity=identity,mapping=mapping['heads'][kind],policy=policy).items()):
        raise ValueError('V3 checkpoint head/cache/mapping/policy/code identity mismatch')
    if value['run_kind']!='train' and not (allow_smoke and value['run_kind']=='smoke'):
        raise ValueError('Smoke checkpoint cannot be used as trained V3')
    model=TemporalHead(len(mapping['heads'][kind]['local_to_official']))
    model.load_state_dict(value['model_state'],strict=True)
    return model.eval(),value


def fit_head(run,kind,policy,mapping,data,identity,device,smoke):
    seed_everything(policy['seed'])
    model=TemporalHead(len(mapping['heads'][kind]['local_to_official'])).to(device)
    # With deterministic CUDA algorithms, disable fused attention kernels; math
    # attention handles these nine tokens cheaply and supports deterministic backward.
    optimizer=torch.optim.AdamW(model.parameters(),lr=policy['learning_rate'],weight_decay=policy['weight_decay'])
    loader,pool=make_loader(data['train'],kind,mapping,policy,smoke)
    directory=run/kind;directory.mkdir();checkpoint=directory/('SMOKE_ONLY.pt' if smoke else 'best.pt')
    best=None;bad=0;updates=0;history=[]
    for epoch in range(1,(1 if smoke else policy['max_epochs'])+1):
        model.train();total=0.;count=0
        for x,y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss=head_loss(model(x.to(device)),y.to(device),kind,mapping)
            if not torch.isfinite(loss): raise ValueError('Nonfinite V3 loss: '+kind)
            loss.backward();optimizer.step();updates+=1;total+=float(loss.detach())*len(x);count+=len(x)
            if smoke and updates>=policy['smoke']['optimizer_updates_per_head']:break
        validation=evaluate_head(model,data['val'],kind,mapping,device,policy['batch_size'],policy['smoke']['val_instances'] if smoke else None)
        score=validation['macro_f1']
        improved,best,bad=checkpoint_selection(score,best,bad,policy['minimum_improvement'])
        if improved:save_checkpoint(checkpoint,model,kind,identity,mapping,policy,smoke,epoch,score)
        history.append(dict(epoch=epoch,optimizer_updates=updates,loss=total/count,validation_macro_f1=score,best_checkpoint_updated=improved,non_improving_epochs=bad))
        storage._atomic_json(directory/'history.json',history)
        print(json.dumps(dict(head=kind,epoch=epoch,loss=total/count,val_macro_f1=score,best=best)),flush=True)
        if not smoke and bad>=policy['early_stopping_patience']:break
    del optimizer,model;gc.collect()
    if device.type=='cuda':torch.cuda.empty_cache()
    saved,payload=load_checkpoint(checkpoint,kind,identity,mapping,policy,allow_smoke=smoke)
    metrics=evaluate_head(saved.to(device),data['val'],kind,mapping,device,policy['batch_size'],policy['smoke']['val_instances'] if smoke else None)
    result=dict(head=kind,checkpoint_sha256=sha(checkpoint),selected_epoch=payload['epoch'],metrics=metrics,
        optimizer_updates=updates,train_pool=pool,parameter_count=sum(p.numel() for p in saved.parameters()))
    del saved;gc.collect()
    if device.type=='cuda':torch.cuda.empty_cache()
    storage._atomic_json(directory/'RESULT.json',result)
    return result


@contextmanager
def math_attention():
    from torch.nn.attention import sdpa_kernel, SDPBackend
    with sdpa_kernel(SDPBackend.MATH): yield


def train_v3(smoke=False):
    lock=read(ROOT/LOCK_FILE)
    with protected_session(lock) as protected, math_attention():
        policy,mapping,data,identity=load_data(lock)
        identity['protected_artifacts_sha256']=protected['sha256']
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        parent=OUTPUT_ROOT/('smoke' if smoke else 'train');parent.mkdir(parents=True,exist_ok=True)
        run=parent/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8]);run.mkdir()
        storage._atomic_json(run/'RUN.json',dict(format=FORMAT,run_kind='smoke' if smoke else 'train',identity=identity,policy=policy,status='RUNNING'))
        results={kind:fit_head(run,kind,policy,mapping,data,identity,device,smoke) for kind in KINDS}
        metrics={k:v['metrics'] for k,v in results.items()}
        report=dict(format=FORMAT,status='COMPLETED',run_kind='smoke' if smoke else 'train',run_directory=str(run),identity=identity,
            heads=results,metrics=metrics,selected_epochs={k:v['selected_epoch'] for k,v in results.items()},device=str(device),
            comparison=None if smoke else compare_baselines(metrics,lock['baseline_metrics']),
            no_leakage=True,video_encoder_executed=False,video_decoding=False,
            interpretation='bounded smoke only; not an evaluation result' if smoke else 'independent per-head macro-F1 selection; no GT-driven routing')
    # Promote only after all heads AND protected byte checks passed.
    storage._atomic_json(run/'RESULT.json',report)
    if not smoke:storage._atomic_json(OUTPUT_ROOT/'train/LATEST.json',dict(run_directory=str(run),result_sha256=sha(run/'RESULT.json')))
    return report


def evaluate_v3(run_dir=None):
    lock=read(ROOT/LOCK_FILE)
    with protected_session(lock) as protected, math_attention():
        policy,mapping,data,identity=load_data(lock);identity['protected_artifacts_sha256']=protected['sha256']
        pointer=read(OUTPUT_ROOT/'train/LATEST.json') if run_dir is None else None
        run=Path(pointer['run_directory'] if pointer else run_dir).resolve()
        if not run.is_relative_to((OUTPUT_ROOT/'train').resolve()):raise ValueError('V3 evaluation requires real train outputs')
        completed=read(run/'RESULT.json')
        if completed.get('status')!='COMPLETED' or completed.get('run_kind')!='train' or completed.get('identity')!=identity:
            raise ValueError('Incomplete, smoke-only or incompatible V3 run')
        if pointer and pointer['result_sha256']!=sha(run/'RESULT.json'):raise ValueError('V3 latest result SHA mismatch')
        seed_everything(policy['seed']);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');metrics={};epochs={}
        for kind in KINDS:
            path=run/kind/'best.pt'
            if sha(path)!=completed['heads'][kind]['checkpoint_sha256']:raise ValueError('V3 best checkpoint SHA mismatch: '+kind)
            model,payload=load_checkpoint(path,kind,identity,mapping,policy)
            metrics[kind]=evaluate_head(model.to(device),data['val'],kind,mapping,device,policy['batch_size']);epochs[kind]=payload['epoch']
            del model;gc.collect()
            if device.type=='cuda':torch.cuda.empty_cache()
        report=dict(format=FORMAT,status='COMPLETED',run_directory=str(run),metrics=metrics,selected_epochs=epochs,identity=identity,
            comparison=compare_baselines(metrics,lock['baseline_metrics']),device=str(device),training=False,files_written=False,
            no_leakage=True,video_encoder_executed=False,video_decoding=False)
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',required=True,choices=('smoke-train-v3','train-heads-v3','evaluate-heads-v3'))
    parser.add_argument('--run-dir',type=Path,help='read-only evaluation only; default latest complete V3 run')
    args=parser.parse_args(argv)
    try:
        if args.run_dir is not None and args.stage!='evaluate-heads-v3':raise ValueError('--run-dir is evaluation only')
        result=evaluate_v3(args.run_dir) if args.stage=='evaluate-heads-v3' else train_v3(args.stage=='smoke-train-v3')
        print(json.dumps(result,indent=2,allow_nan=False));return 0
    except Exception as error:
        print(json.dumps(dict(status='FAILED',error_type=type(error).__name__,error=str(error))));return 1


if __name__=='__main__':raise SystemExit(main())
