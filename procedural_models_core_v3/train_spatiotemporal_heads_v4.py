"""Manual, inactive V4 cached-feature experiment. Evaluation is read-only."""
import argparse
from contextlib import contextmanager, ExitStack
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import re
import uuid
import numpy as np
import torch
from integrity import ROOT, read, sha, digest
import feature_extraction as storage
from temporal_feature_pilot import protected_sha
from label_audit import split_integrity
from frozen_classifier import seed_everything, map_targets
from train_frozen_heads import _atomic_checkpoint, checkpoint_selection
from train_temporal_heads_v3 import read_lock, validate_mapping, evaluate_head, math_attention
from spatiotemporal_classifier_v4 import SpatiotemporalHead, make_loader, head_loss, compare_baselines

FORMAT = 'CORE_V4_SPATIOTEMPORAL_CLASSIFIER_V1'
CACHE_FORMAT = 'CORE_V3_SPATIOTEMPORAL_VIDEOMAE_FULL_V1'
POLICY_FILE = 'SPATIOTEMPORAL_HEADS_V4_POLICY.json'
LOCK_FILE = 'SPATIOTEMPORAL_HEADS_V4_INPUT_LOCK.json'
MAP_FILE = 'FROZEN_HEADS_CLASS_MAP.json'
CACHE = ROOT/'feature_caches/videomae_spatiotemporal_full'
OUTPUT_ROOT = ROOT/'classifier_runs_v4_spatiotemporal'
KINDS = ('verb','noun','action')
COUNTS = {'train':8417,'val':3493}
ENTRY_FILES = {'feature.npy','metadata.json','STAGED.json','COMPLETED.json'}
PROTECTED_DIRS = ('feature_caches/videomae_full','feature_caches/videomae_pilot',
    'feature_caches/videomae_temporal_pilot','feature_caches/videomae_temporal_full',
    'feature_caches/videomae_spatiotemporal_pilot','feature_caches/videomae_spatiotemporal_full',
    'classifier_runs','classifier_runs_v2','classifier_runs_v3_temporal','hierarchy_audits','soft_fusion_audits',
    'checkpoints/videomae-small-finetuned-ssv2')
CACHE_PROTECTION = {
    'feature_caches/videomae_full':'writer_lock',
    'feature_caches/videomae_pilot':'historical_frozen_inventory',
    'feature_caches/videomae_temporal_pilot':'writer_lock',
    'feature_caches/videomae_temporal_full':'writer_lock',
    'feature_caches/videomae_spatiotemporal_pilot':'writer_lock',
    'feature_caches/videomae_spatiotemporal_full':'writer_lock',
}


def validate_lock(lock):
    if lock.get('format') != FORMAT or lock.get('version') != '1.0.0' or digest({k:v for k,v in lock.items() if k!='lock_sha256'}) != lock.get('lock_sha256'):
        raise ValueError('V4 input-lock identity mismatch')
    for name,expected in lock['source_files_sha256'].items():
        path=(ROOT/name).resolve()
        if not path.is_relative_to(ROOT.resolve()) or sha(path)!=expected:
            raise ValueError('V4 protected implementation/mapping/baseline changed: '+name)
    for name,expected in lock['cache_files_sha256'].items():
        path=(CACHE/name).resolve()
        if not path.is_relative_to(CACHE.resolve()) or sha(path)!=expected:
            raise ValueError('V4 frozen cache manifest/plan changed: '+name)
    return lock


def legacy_inventory(lock,name):
    """Recover an existing historical attestation, never bless current bytes."""
    if CACHE_PROTECTION.get(name)!='historical_frozen_inventory':
        raise ValueError('Not an explicitly supported legacy cache: '+name)
    spec=lock.get('legacy_protected_artifacts',{}).get(name,{})
    path=CACHE/'PROTECTED_INVENTORY.json'
    if (spec.get('mechanism')!='historical_frozen_inventory' or path.is_symlink()
            or sha(path)!=spec.get('historical_inventory_file_sha256')):
        raise ValueError('Legacy historical inventory SHA mismatch: '+name)
    historical=read(path)
    identity=digest({k:v for k,v in historical.items() if k!='identity_sha256'})
    if historical.get('identity_sha256')!=identity or read(CACHE/'PLAN.json').get('protected_inventory_sha256')!=identity:
        raise ValueError('Legacy inventory is not bound to the frozen cache plan: '+name)
    entry=historical.get('directories',{}).get(name,{})
    if entry.get('exists') is not True or not entry.get('files') or digest(entry)!=spec.get('historical_artifact_sha256'):
        raise ValueError('Legacy frozen artifact identity mismatch: '+name)
    return entry['files']


def protected_snapshot(lock, readers=()):
    files={};directories={}
    roots=[(name,ROOT/name) for name in PROTECTED_DIRS]
    roots += [('project/'+p.name,p) for p in sorted(ROOT.parent.glob('procedural_models_dev2*'))]
    roots += [('active_backend',ROOT.parent/'backend/app')]
    for name,root in roots:
        if root.is_symlink() or not root.is_dir():raise ValueError('Missing/unsafe protected directory: '+name)
        directories[name]=True
        legacy=CACHE_PROTECTION.get(name)=='historical_frozen_inventory'
        actual={}
        for path in sorted(root.rglob('*')):
            if '__pycache__' in path.parts and not legacy:continue
            if path.is_symlink():raise ValueError('Protected symlink rejected: '+str(path))
            if path.is_file():
                reader=next((r for r in readers if r[0]==path.resolve()),None)
                relative=path.relative_to(root).as_posix()
                actual[relative]=[path.stat().st_size,protected_sha(path,reader)]
                files[name+'/'+relative]=actual[relative]
        if legacy and actual!=legacy_inventory(lock,name):
            raise ValueError('Legacy frozen cache inventory/hash mismatch: '+name)
    for name in lock['source_files_sha256']:files['core/'+name]=[ (ROOT/name).stat().st_size,sha(ROOT/name)]
    env=ROOT.parent/'backend/.env'
    files['active_environment']=[env.stat().st_size,sha(env)] if env.exists() else None
    return dict(sha256=digest(dict(files=files,directories=directories)))


@contextmanager
def protected_session(lock):
    validate_lock(lock)
    with ExitStack() as stack:
        readers=[]
        for name in PROTECTED_DIRS:
            if name.startswith('feature_caches/'):
                root=ROOT/name
                if root.is_symlink() or not root.is_dir():raise ValueError('Missing/unsafe protected directory: '+name)
                mechanism=CACHE_PROTECTION.get(name)
                if mechanism=='historical_frozen_inventory':continue
                if mechanism!='writer_lock':raise ValueError('Unknown protected-cache integrity mechanism: '+name)
                path=ROOT/name/'FULL_EXTRACTION.lock'
                if path.is_symlink() or not path.is_file():raise ValueError('Protected modern cache has no writer-lock file: '+name)
                readers.append(stack.enter_context(read_lock(path)))
        before=protected_snapshot(lock,readers)
        try:yield before
        finally:
            validate_lock(lock)
            if protected_snapshot(lock,readers)!=before:
                raise ValueError('Protected caches/classifiers/audits/active pipeline changed during V4')


def validate_policy(policy,lock):
    if policy!=lock['policy'] or policy['format']!=FORMAT or policy['active'] or policy['feature_shape']!=[8,2,2,384] or policy['head_sizes']!={'verb':24,'noun':74,'action':320}:
        raise ValueError('V4 frozen policy/shape/head sizes differ')
    v3=read(ROOT/'TEMPORAL_HEADS_V3_POLICY.json')
    for name in ('optimizer','learning_rate','weight_decay','seed','max_epochs','early_stopping_patience','minimum_improvement','selection','loss','sampling','smoke'):
        if policy[name]!=v3[name]:raise ValueError('V4 must retain V3 training policy: '+name)
    if type(policy['batch_size']) is not int or not 1<=policy['batch_size']<=32 or policy['automatic_batch_reduction']:
        raise ValueError('V4 requires explicitly pinned batch size 1..32; no automatic reduction')


def cache_inventory(rows):
    state=storage.cache_inventory(CACHE,rows)
    if state['observed_entry_counts']!=COUNTS or state['unexpected_cache_entries'] or state['incomplete_transactions']:
        raise ValueError('Missing/unexpected/incomplete spatial-temporal cache inventory')
    allowed={'FULL_EXTRACTION.lock','PLAN.json','PROTECTED_INVENTORY.json','MANIFEST.json','MANIFEST.sha256.json','REPORT.json','PROGRESS.json','ATTEMPTS.jsonl','RECOVERY.jsonl'}
    for path in CACHE.iterdir():
        if path.name in COUNTS and path.is_dir() and not path.is_symlink():continue
        if path.name=='.transactions' and path.is_dir() and not path.is_symlink() and not any(path.iterdir()):continue
        if (path.name in allowed or re.fullmatch(r'RUN_[0-9a-f]{10}\.json',path.name)) and path.is_file() and not path.is_symlink():continue
        raise ValueError('Unexpected/incomplete spatial cache root entry: '+path.name)


def validate_manifest(manifest,checksum,plan,rows,lock):
    if (manifest.get('format')!=CACHE_FORMAT or manifest.get('version')!='1.0.0' or manifest.get('status')!='COMPLETE'
            or manifest.get('counts')!=COUNTS or manifest.get('total_instances')!=sum(COUNTS.values())
            or manifest.get('shape')!=[8,2,2,384] or manifest.get('dtype')!='float32'):
        raise ValueError('V4 requires frozen11910-entry float32[8,2,2,384] spatial cache')
    if digest({k:v for k,v in manifest.items() if k!='artifact_sha256'})!=manifest.get('artifact_sha256') or manifest['artifact_sha256']!=lock['cache_identity']['artifact_sha256']:
        raise ValueError('V4 cache artifact identity mismatch')
    if checksum!=dict(file='MANIFEST.json',sha256=sha(CACHE/'MANIFEST.json'),artifact_sha256=manifest['artifact_sha256']):
        raise ValueError('V4 manifest checksum mismatch')
    if digest({k:v for k,v in plan.items() if k!='plan_sha256'})!=plan.get('plan_sha256') or plan['plan_sha256']!=manifest['plan_sha256'] or plan['plan_sha256']!=lock['cache_identity']['plan_sha256']:
        raise ValueError('V4 cache plan identity mismatch')
    if any(plan.get(k)!=manifest[k] for k in ('format','version','counts','total_instances','shape','dtype','geometry','tolerance','original_plan_sha256','temporal_full_manifest_sha256','validated_pilot')):
        raise ValueError('V4 cache plan/manifest contract mismatch')
    if manifest['geometry']['token_order']!='T,H,W,D' or [manifest['geometry'][k] for k in ('temporal_steps','spatial_height','spatial_width','hidden_size')]!=[8,14,14,384] or manifest['tolerance']!={'rtol':1e-5,'atol':1e-6}:
        raise ValueError('V4 frozen spatial representation/geometry differs')
    identities=[dict(instance_id=r['instance_id'],split=r['split']) for r in rows]
    if (len(rows)!=sum(COUNTS.values()) or {s:sum(r['split']==s for r in rows) for s in COUNTS}!=COUNTS
            or plan['instances']!=identities or [dict(instance_id=r['instance_id'],split=r['split']) for r in manifest['instances']]!=identities):
        raise ValueError('V4 cache registered source ownership/order/counts differ')


_MISSING='<missing>'


def provenance_mismatch(instance_id,field,expected,observed):
    def compact(value):
        text=json.dumps(value,ensure_ascii=True,allow_nan=True,separators=(',',':'),default=str)
        return text if len(text)<=240 else text[:237]+'...'
    raise ValueError('Spatial provenance mismatch: instance_id='+str(instance_id)+' field='+field+
        ' expected='+compact(expected)+' observed='+compact(observed))


def require_equal(instance_id,field,expected,observed):
    """Find the first exact mismatch without dumping an entire metadata object."""
    if isinstance(expected,dict) and isinstance(observed,dict):
        for key in expected:require_equal(instance_id,field+'.'+key,expected[key],observed.get(key,_MISSING))
        for key in observed:
            if key not in expected:provenance_mismatch(instance_id,field+'.'+key,_MISSING,observed[key])
    elif isinstance(expected,list) and isinstance(observed,list):
        if len(expected)!=len(observed):provenance_mismatch(instance_id,field+'.length',len(expected),len(observed))
        for index,(a,b) in enumerate(zip(expected,observed)):require_equal(instance_id,field+'['+str(index)+']',a,b)
    elif expected!=observed:provenance_mismatch(instance_id,field,expected,observed)


def validate_spatial_provenance(provenance,row,plan):
    # Core V3 stores the selected centred clip, not the full fine annotation.
    # Calling its exact rational helper also preserves short-interval semantics.
    from assembly_dataset import clip_times
    instance=row['instance_id']
    if not isinstance(provenance,dict):provenance_mismatch(instance,'extraction_provenance','required provenance object',provenance)
    config=read(ROOT/'CONFIG.json');identity=plan['baseline_identity']
    require_equal(instance,'baseline_identity.config_sha256',identity['config_sha256'],sha(ROOT/'CONFIG.json'))
    require_equal(instance,'config.clips.frames',16,config['clips']['frames'])
    lo,hi,_=clip_times(row,seconds=config['clips']['seconds'],count=config['clips']['frames'])
    expected=dict(instance_id=instance,recording_id=row['recording_id'],source_sha256=row['source']['source_sha256'],
        view=row['view'],annotation_sha256=row['annotation_sha256'],clip=[lo,hi],preprocessing_sha256=identity['preprocessing_sha256'])
    for key,value in expected.items():require_equal(instance,'extraction_provenance.'+key,value,provenance.get(key,_MISSING))
    # Preserve the original extractor's strict 16-PTS, padding and interval checks.
    try:storage.validate_provenance(provenance,row,identity,config)
    except (ValueError,TypeError) as error:
        provenance_mismatch(instance,'extraction_provenance.decoded_pts/padding',
            '16 chronological finite PTS within the canonical half-open clip and 16 boolean padding flags',
            dict(error=str(error),decoded_pts=provenance.get('decoded_pts',_MISSING),padding=provenance.get('padding',_MISSING)))


def load_entry(row,record,plan,manifest):
    if row['split'] not in COUNTS or not re.fullmatch(r'[0-9a-f]{64}',row['instance_id']):raise ValueError('Unsafe V4 source identity')
    instance=row['instance_id']
    require_equal(instance,'manifest.instance_id',instance,record.get('instance_id',_MISSING))
    require_equal(instance,'manifest.split',row['split'],record.get('split',_MISSING))
    directory=CACHE/row['split']/row['instance_id']
    if directory.is_symlink() or directory.parent.is_symlink() or not directory.is_dir() or {p.name for p in directory.iterdir()}!=ENTRY_FILES or any(p.is_symlink() or not p.is_file() for p in directory.iterdir()):
        raise ValueError('Invalid/incomplete spatial cache payload: '+row['instance_id'])
    commit=read(directory/'COMPLETED.json');meta=read(directory/'metadata.json');staged=read(directory/'STAGED.json')
    for key,value in dict(format=CACHE_FORMAT,version='1.0.0',instance=row,shape=[8,2,2,384],dtype='float32',geometry=manifest['geometry'],plan_sha256=plan['plan_sha256']).items():
        require_equal(instance,'metadata.'+key,value,meta.get(key,_MISSING))
    provenance=meta.get('extraction_provenance',_MISSING)
    validate_spatial_provenance(provenance,row,plan)
    hashes={n:sha(directory/n) for n in sorted(ENTRY_FILES-{'COMPLETED.json'})}
    expected=dict(format=CACHE_FORMAT,version='1.0.0',status='COMPLETE',instance_id=row['instance_id'],plan_sha256=plan['plan_sha256'],files_sha256=hashes)
    require_equal(instance,'completion',expected,commit)
    require_equal(instance,'manifest.record',dict(instance_id=row['instance_id'],split=row['split'],files_sha256=hashes,completed_sha256=sha(directory/'COMPLETED.json'),reference_binding=meta['reference_binding'],provenance_sha256=digest(provenance)),record)
    if staged!=dict(format=CACHE_FORMAT,state='VALIDATED_STAGED',instance_id=row['instance_id'],plan_sha256=plan['plan_sha256'],files_sha256={n:hashes[n] for n in ('feature.npy','metadata.json')}):
        raise ValueError('Spatial staged identity differs')
    if set(meta['reconstruction'])!={'temporal','original_vector'} or not all(c.get('passed') is True for c in meta['reconstruction'].values()):
        raise ValueError('Spatial cache reconstruction did not pass')
    # Hash-reference check only: classifier inputs come exclusively from spatial cache.
    for name,root in (('original',ROOT/'feature_caches/videomae_full'),('temporal_full',ROOT/'feature_caches/videomae_temporal_full')):
        reference=root/row['split']/row['instance_id']
        require_equal(instance,'reference_binding.'+name+'_completion_sha256',meta['reference_binding'].get(name+'_completion_sha256',_MISSING),sha(reference/'COMPLETED.json'))
        require_equal(instance,'reference_binding.'+name+'_feature_sha256',meta['reference_binding'].get(name+'_feature_sha256',_MISSING),sha(reference/'feature.npy'))
        reference_meta=read(reference/'metadata.json')
        require_equal(instance,name+'.metadata.instance',row,reference_meta.get('instance',_MISSING))
        require_equal(instance,name+'.extraction_provenance',provenance,reference_meta.get('extraction_provenance',_MISSING))
    feature=np.load(directory/'feature.npy',allow_pickle=False)
    if feature.shape!=(8,2,2,384) or feature.dtype!=np.float32 or not np.isfinite(feature).all():raise ValueError('Expected finite float32[8,2,2,384]')
    return feature


def load_data(lock):
    policy=read(ROOT/POLICY_FILE);validate_policy(policy,lock)
    mapping=read(ROOT/MAP_FILE)
    if {k:len(mapping['heads'][k]['local_to_official']) for k in KINDS}!=policy['head_sizes']:raise ValueError('V4 locked class sizes differ')
    rows=read(ROOT/'LOCAL_DATA_MANIFEST.json')['fine_instances']
    integrity=split_integrity(rows);validate_mapping(rows,mapping)
    manifest=read(CACHE/'MANIFEST.json');plan=read(CACHE/'PLAN.json')
    validate_manifest(manifest,read(CACHE/'MANIFEST.sha256.json'),plan,rows,lock);cache_inventory(rows)
    # Preallocate once: ~558MiB total. No copies of videos or backbone tensors.
    arrays={s:np.empty((n,8,2,2,384),dtype=np.float32) for s,n in COUNTS.items()};selected={s:[] for s in COUNTS}
    for row,record in zip(rows,manifest['instances']):
        split=row['split'];arrays[split][len(selected[split])]=load_entry(row,record,plan,manifest);selected[split].append(row)
    data={s:dict(features=torch.from_numpy(arrays[s]),rows=selected[s],targets=map_targets(selected[s],mapping)) for s in COUNTS}
    identity=dict(format=FORMAT,cache_format=CACHE_FORMAT,cache_artifact_sha256=manifest['artifact_sha256'],cache_manifest_sha256=sha(CACHE/'MANIFEST.json'),
        cache_plan_sha256=plan['plan_sha256'],feature_shape=[8,2,2,384],counts=COUNTS,input_lock_sha256=sha(ROOT/LOCK_FILE),
        policy_sha256=sha(ROOT/POLICY_FILE),class_policy_identity=sha(ROOT/MAP_FILE),no_leakage=integrity['no_leakage'],
        seed=policy['seed'],code_sha256={n:sha(ROOT/n) for n in ('spatiotemporal_classifier_v4.py','train_spatiotemporal_heads_v4.py')})
    return policy,mapping,data,identity


def save_checkpoint(path,model,kind,identity,mapping,policy,smoke,epoch,score):
    _atomic_checkpoint(path,dict(format=FORMAT,kind=kind,run_kind='smoke' if smoke else 'train',identity=identity,
        mapping=mapping['heads'][kind],policy=policy,epoch=epoch,validation_macro_f1=score,
        model_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}))


def load_checkpoint(path,kind,identity,mapping,policy,allow_smoke=False):
    payload=torch.load(path,map_location='cpu',weights_only=True)
    if any(payload.get(k)!=v for k,v in dict(format=FORMAT,kind=kind,identity=identity,mapping=mapping['heads'][kind],policy=policy).items()):
        raise ValueError('V4 checkpoint head/cache/mapping/policy identity mismatch')
    if payload['run_kind']!='train' and not (allow_smoke and payload['run_kind']=='smoke'):raise ValueError('Smoke cannot be used as real V4 training')
    model=SpatiotemporalHead(len(mapping['heads'][kind]['local_to_official']))
    model.load_state_dict(payload['model_state'],strict=True)
    return model.eval(),payload


def fit_head(run,kind,policy,mapping,data,identity,device,smoke):
    seed_everything(policy['seed']);model=optimizer=saved=None
    try:
        model=SpatiotemporalHead(len(mapping['heads'][kind]['local_to_official'])).to(device)
        optimizer=torch.optim.AdamW(model.parameters(),lr=policy['learning_rate'],weight_decay=policy['weight_decay'])
        loader,pool=make_loader(data['train'],kind,mapping,policy,smoke)
        directory=run/kind;directory.mkdir();checkpoint=directory/('SMOKE_ONLY.pt' if smoke else 'best.pt')
        best=None;bad=0;updates=0;history=[]
        for epoch in range(1,(1 if smoke else policy['max_epochs'])+1):
            model.train();total=0.;count=0
            for x,y in loader:
                optimizer.zero_grad(set_to_none=True)
                loss=head_loss(model(x.to(device)),y.to(device),kind,mapping)
                if not torch.isfinite(loss):raise ValueError('Nonfinite V4 loss: '+kind)
                loss.backward();optimizer.step();updates+=1;total+=float(loss.detach())*len(x);count+=len(x)
                if smoke and updates>=policy['smoke']['optimizer_updates_per_head']:break
            validation=evaluate_head(model,data['val'],kind,mapping,device,policy['batch_size'],policy['smoke']['val_instances'] if smoke else None)
            score=validation['macro_f1'];improved,best,bad=checkpoint_selection(score,best,bad,policy['minimum_improvement'])
            if improved:save_checkpoint(checkpoint,model,kind,identity,mapping,policy,smoke,epoch,score)
            history.append(dict(epoch=epoch,optimizer_updates=updates,loss=total/count,validation=validation,best_checkpoint_updated=improved,non_improving_epochs=bad))
            storage._atomic_json(directory/'history.json',history)
            print(json.dumps(dict(head=kind,epoch=epoch,loss=total/count,val_macro_f1=score,best=best)),flush=True)
            if not smoke and bad>=policy['early_stopping_patience']:break
        del optimizer,model;optimizer=model=None;gc.collect()
        if device.type=='cuda':torch.cuda.empty_cache()
        saved,payload=load_checkpoint(checkpoint,kind,identity,mapping,policy,allow_smoke=smoke)
        metrics=evaluate_head(saved.to(device),data['val'],kind,mapping,device,policy['batch_size'],policy['smoke']['val_instances'] if smoke else None)
        result=dict(head=kind,checkpoint_sha256=sha(checkpoint),selected_epoch=payload['epoch'],metrics=metrics,
            optimizer_updates=updates,train_pool=pool,parameter_count=sum(p.numel() for p in saved.parameters()))
        storage._atomic_json(directory/'RESULT.json',result)
        return result
    except torch.cuda.OutOfMemoryError as error:
        raise RuntimeError('V4 classifier exceeded GPU memory at the explicitly pinned batch size; no automatic batch reduction. Freeze a revised policy before retrying.') from error
    finally:
        del optimizer,model,saved;gc.collect()
        if device.type=='cuda':torch.cuda.empty_cache()


def integrity_fields(identity,device,training):
    return dict(no_leakage=identity['no_leakage'],training=training,video_encoder_executed=False,video_decoding=False,
        cache_identity=identity['cache_format'],cache_artifact_sha256=identity['cache_artifact_sha256'],
        counts=identity['counts'],feature_shape=identity['feature_shape'],class_policy_identity=identity['class_policy_identity'],
        seed=identity['seed'],device=str(device))


def comparisons(metrics,lock):
    result=compare_baselines(metrics,lock['baseline_metrics'])
    return dict(heads=result,soft_fusion_context_only=lock['soft_fusion_context'],
        interpretation='raw individual heads compared to V3; macro-F1 primary; soft fusion is not a classifier-head baseline')


def train_v4(smoke=False):
    lock=read(ROOT/LOCK_FILE)
    with protected_session(lock) as protected,math_attention():
        policy,mapping,data,identity=load_data(lock);identity['protected_artifacts_sha256']=protected['sha256']
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        parent=OUTPUT_ROOT/('smoke' if smoke else 'train');parent.mkdir(parents=True,exist_ok=True)
        run=parent/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8]);run.mkdir()
        storage._atomic_json(run/'RUN.json',dict(format=FORMAT,run_kind='smoke' if smoke else 'train',identity=identity,policy=policy,status='RUNNING'))
        try:
            results={kind:fit_head(run,kind,policy,mapping,data,identity,device,smoke) for kind in KINDS}
            metrics={k:v['metrics'] for k,v in results.items()}
            report=dict(format=FORMAT,status='COMPLETED',run_kind='smoke' if smoke else 'train',run_directory=str(run),identity=identity,
                heads=results,metrics=metrics,selected_epochs={k:v['selected_epoch'] for k,v in results.items()},
                comparison=None if smoke else comparisons(metrics,lock),policy=policy,
                interpretation='bounded plumbing smoke only; NOT scientific results' if smoke else 'independent per-head validation macro-F1 selection',
                **integrity_fields(identity,device,True))
        except Exception as error:
            storage._atomic_json(run/'FAILED.json',dict(status='FAILED',error_type=type(error).__name__,error=str(error),identity=identity))
            raise
    # Never promote a run before protected before/after checks pass.
    storage._atomic_json(run/'RESULT.json',report)
    if not smoke:storage._atomic_json(OUTPUT_ROOT/'train/LATEST.json',dict(run_directory=str(run),result_sha256=sha(run/'RESULT.json')))
    return report


def evaluate_v4(run_dir=None):
    lock=read(ROOT/LOCK_FILE)
    with protected_session(lock) as protected,math_attention():
        policy,mapping,data,identity=load_data(lock);identity['protected_artifacts_sha256']=protected['sha256']
        pointer=read(OUTPUT_ROOT/'train/LATEST.json') if run_dir is None else None
        run=Path(pointer['run_directory'] if pointer else run_dir).resolve()
        if not run.is_relative_to((OUTPUT_ROOT/'train').resolve()):raise ValueError('V4 evaluation requires real V4 train outputs')
        completed=read(run/'RESULT.json')
        if completed.get('status')!='COMPLETED' or completed.get('run_kind')!='train' or completed.get('identity')!=identity:
            raise ValueError('Incomplete, smoke-only or incompatible V4 run')
        if pointer and pointer['result_sha256']!=sha(run/'RESULT.json'):raise ValueError('V4 latest result SHA mismatch')
        seed_everything(policy['seed']);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');metrics={};epochs={}
        for kind in KINDS:
            path=run/kind/'best.pt'
            if sha(path)!=completed['heads'][kind]['checkpoint_sha256']:raise ValueError('V4 selected checkpoint SHA mismatch: '+kind)
            model,payload=load_checkpoint(path,kind,identity,mapping,policy)
            try:
                metrics[kind]=evaluate_head(model.to(device),data['val'],kind,mapping,device,policy['batch_size']);epochs[kind]=payload['epoch']
                if epochs[kind]!=completed['heads'][kind]['selected_epoch']:raise ValueError('V4 selected epoch mismatch')
            finally:
                del model;gc.collect()
                if device.type=='cuda':torch.cuda.empty_cache()
        report=dict(format=FORMAT,status='COMPLETED',run_directory=str(run),metrics=metrics,selected_epochs=epochs,identity=identity,
            comparison=comparisons(metrics,lock),files_written=False,**integrity_fields(identity,device,False))
    return report


def concise_report(report):
    result={k:v for k,v in report.items() if k not in ('heads','metrics','comparison')}
    result['metrics']={k:{n:v for n,v in values.items() if n not in ('per_class','oov_instances','confusion_summary')} for k,values in report.get('metrics',{}).items()}
    if report.get('comparison'):
        result['comparison']={**report['comparison'],'heads':{k:{n:v for n,v in c.items() if n not in ('against_v3','against_best_previous_head')} for k,c in report['comparison']['heads'].items()}}
        for kind in KINDS:
            for name in ('against_v3','against_best_previous_head'):
                result['comparison']['heads'][kind][name]=report['comparison']['heads'][kind][name]['metrics']
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',required=True,choices=('smoke-train-v4','train-heads-v4','evaluate-heads-v4'))
    parser.add_argument('--run-dir',type=Path,help='read-only evaluation only; default latest completed V4 run')
    parser.add_argument('--json',action='store_true',help='full report including per-class F1 on stdout; may redirect to a NEW report file')
    args=parser.parse_args(argv)
    try:
        if args.run_dir is not None and args.stage!='evaluate-heads-v4':raise ValueError('--run-dir is evaluation only')
        report=evaluate_v4(args.run_dir) if args.stage=='evaluate-heads-v4' else train_v4(args.stage=='smoke-train-v4')
        print(json.dumps(report if args.json else concise_report(report),indent=2,allow_nan=False));return 0
    except Exception as error:
        print(json.dumps(dict(status='FAILED',error_type=type(error).__name__,error=str(error),
            training_requested=args.stage!='evaluate-heads-v4',training_completed=False,
            video_encoder_executed=False,video_decoding=False)));return 1


if __name__=='__main__':raise SystemExit(main())
