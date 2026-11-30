"""Separate15-instance temporal pilot. Existing vector caches/classifiers are read-only."""
import argparse
from contextlib import contextmanager
from copy import deepcopy
import gc
import hashlib
import json
import os
from pathlib import Path
import uuid
import numpy as np
import torch
from integrity import ROOT,read,sha,digest,write_new
import feature_extraction as baseline
import label_audit
from checkpoint_preprocessing import checkpoint_directory
from temporal_videomae import TemporalVideoMAE,infer_token_grid

POLICY_FILE='TEMPORAL_PILOT_POLICY.json'
STATIC_PROTECTED=('videomae_model.py','assembly_dataset.py','checkpoint_preprocessing.py','CONFIG.json',
    'LOCAL_DATA_MANIFEST.json','SPLIT_LOCK.json','frozen_classifier.py','train_frozen_heads.py',
    'FROZEN_HEADS_POLICY.json','FROZEN_HEADS_CLASS_MAP.json','frozen_classifier_v2.py',
    'train_frozen_heads_v2.py','FROZEN_HEADS_V2_POLICY.json','FROZEN_HEADS_V2_V1_BASELINE.json')


def output_directory():return ROOT/'feature_caches/videomae_temporal_pilot'


def policy():
    value=read(ROOT/POLICY_FILE)
    if value['active'] or value['counts']!={'train':10,'val':5} or value['expected_shape']!=[8,384]:raise ValueError('Temporal pilot must remain inactive and exactly10TRAIN/5VAL,8x384')
    if (value['reconstruction']['rtol'],value['reconstruction']['atol'])!=(1e-5,1e-6):raise ValueError('Strict reconstruction tolerance changed')
    return value


@contextmanager
def locked_baseline():
    """Yield the read-lock handle so its own bytes can also be hashed on Windows."""
    path=baseline.DEFAULT_FULL_OUTPUT/'FULL_EXTRACTION.lock';handle=path.open('rb');locked=False
    try:
        handle.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBRLCK,1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(),fcntl.LOCK_SH|fcntl.LOCK_NB)
        locked=True
        yield path.resolve(),handle
    finally:
        if locked:
            handle.seek(0)
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(),fcntl.LOCK_UN)
        handle.close()


def protected_sha(path,reader=None):
    if reader is None or path.resolve()!=reader[0]:return sha(path)
    # Windows range locks block an independent handle, including one in the same
    # process. Read via the handle owning the lock; never unlock to take a hash.
    stream=reader[1];position=stream.tell();value=hashlib.sha256()
    try:
        stream.seek(0)
        for block in iter(lambda:stream.read(8*1024**2),b''):value.update(block)
    finally:stream.seek(position)
    return value.hexdigest()


def protected_snapshot(config,reader=None):
    result=dict(directories={},files={})
    for name in config['protected_directories']:
        root=(ROOT/name).resolve()
        if not root.is_relative_to(ROOT.resolve()):raise ValueError('Protected root escapes Core')
        files={}
        if root.exists():
            for path in sorted(root.rglob('*')):
                if path.is_symlink():raise ValueError('Protected tree contains a symlink: '+str(path))
                if path.is_file():files[path.relative_to(root).as_posix()]=[protected_sha(path,reader),path.stat().st_size]
        result['directories'][name]=dict(exists=root.exists(),files=files)
    for name in STATIC_PROTECTED:result['files'][name]=sha(ROOT/name)
    result['identity_sha256']=digest(result)
    return result


def check_protection(expected,config,reader=None):
    if digest({k:v for k,v in expected.items() if k!='identity_sha256'})!=expected['identity_sha256']:
        raise ValueError('Protected inventory identity is corrupt')
    current=protected_snapshot(config,reader)
    if current!=expected:
        changed=[]
        for name,value in expected['directories'].items():
            other=current['directories'].get(name,{})
            if value.get('exists')!=other.get('exists'):changed.append(name+' (existence changed)')
            a,b=value.get('files',{}),other.get('files',{})
            changed.extend(name+'/'+file for file in sorted(set(a)|set(b)) if a.get(file)!=b.get(file))
        changed.extend(name for name,value in expected['files'].items() if current['files'].get(name)!=value)
        raise ValueError('Protected vector cache/classifier artifacts changed: '+str(changed))
    return dict(old_vector_caches_byte_unchanged=True,v1_v2_code_outputs_unchanged=True,
        protected_file_count=sum(len(v['files']) for v in expected['directories'].values())+len(expected['files']))


def load_setup(config):
    context,full_plan,_,taxonomy,_=label_audit.load_audit_context(baseline.DEFAULT_FULL_OUTPUT)
    rows=baseline.select_instances(context['manifest'],10,5)
    label_audit.split_integrity(rows)
    for row in rows:label_audit.validate_labels(row,taxonomy)
    directory=checkpoint_directory(context['config'])
    if sha(directory/'config.json')!=context['identity']['checkpoint_files_sha256']['config.json']:
        raise ValueError('Checkpoint geometry config SHA differs from verified baseline')
    grid=infer_token_grid(read(directory/'config.json'))
    if [grid['temporal_steps'],grid['hidden_size']]!=config['expected_shape']:raise ValueError('Checkpoint does not produce the required8x384 temporal representation')
    return context,full_plan,rows,grid,directory


def temporal_plan(config,context,full_plan,rows,grid,protected):
    result=dict(format=config['format'],counts=config['counts'],geometry=grid,tolerance=config['reconstruction'],
        baseline_plan_sha256=full_plan['plan_sha256'],baseline_identity=context['identity'],
        policy_sha256=sha(ROOT/POLICY_FILE),code_sha256={n:sha(ROOT/n) for n in ('temporal_videomae.py','temporal_feature_pilot.py')},
        protected_inventory_sha256=protected['identity_sha256'],
        instances=[dict(instance_id=r['instance_id'],split=r['split']) for r in rows])
    result['plan_sha256']=digest(result)
    return result


def read_baseline(row,context,full_plan):
    directory=baseline.DEFAULT_FULL_OUTPUT/row['split']/row['instance_id']
    meta=baseline.verify_entry(directory,row,full_plan,context)
    return np.load(directory/'feature.npy',allow_pickle=False),meta,read(directory/'COMPLETED.json')['files_sha256']


def compare_vector(actual,expected,tolerance):
    if actual.shape!=(384,) or expected.shape!=(384,) or actual.dtype!=np.float32 or expected.dtype!=np.float32:
        raise ValueError('Reconstruction requires float32[384] vectors')
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():raise ValueError('Nonfinite reconstruction/baseline')
    error=np.abs(actual.astype(np.float64)-expected.astype(np.float64))
    budget=tolerance['atol']+tolerance['rtol']*np.abs(expected.astype(np.float64))
    result=dict(max_absolute_error=float(error.max()),mean_absolute_error=float(error.mean()),max_error_budget_ratio=float((error/budget).max()),passed=bool((error<=budget).all()))
    if not result['passed']:raise ValueError('Strict baseline reconstruction failed: '+str(result))
    return result


def reconstruct(temporal,same_pass,reference,config):
    if temporal.shape!=tuple(config['expected_shape']) or temporal.dtype!=np.float32 or not np.isfinite(temporal).all():
        raise ValueError('Expected finite float32[8,384] temporal feature')
    mean=torch.from_numpy(temporal).mean(dim=0).numpy()
    return dict(temporal_mean_vs_verified_baseline=compare_vector(mean,reference,config['reconstruction']),
        same_pass_mean_vs_verified_baseline=compare_vector(same_pass,reference,config['reconstruction']),
        temporal_mean_vs_same_pass_mean=compare_vector(mean,same_pass,config['reconstruction']))


def tubelet_evidence(provenance,grid):
    size=grid['tubelet_size'];pts=provenance['decoded_pts']
    return [dict(tubelet_index=i,input_frame_indices=list(range(i*size,(i+1)*size)),
        decoded_pts=pts[i*size:(i+1)*size]) for i in range(grid['temporal_steps'])]


def verify_entry(directory,row,plan,context,full_plan,config):
    commit=read(directory/'COMPLETED.json')
    if commit.get('format')!=config['format'] or commit.get('instance_id')!=row['instance_id']:raise ValueError('Invalid temporal completion record')
    for name in ('feature.npy','same_pass_mean.npy','metadata.json'):
        if sha(directory/name)!=commit['files_sha256'].get(name):raise ValueError('Temporal cache SHA mismatch: '+name)
    meta=read(directory/'metadata.json')
    if meta.get('format')!=config['format'] or meta.get('dtype')!='float32' or meta.get('feature_shape')!=config['expected_shape'] or meta.get('instance')!=row or meta.get('plan_sha256')!=plan['plan_sha256'] or meta.get('geometry')!=plan['geometry']:
        raise ValueError('Temporal instance/labels/split/geometry/plan mismatch')
    reference,old_meta,old_hashes=read_baseline(row,context,full_plan)
    if meta.get('baseline_files_sha256')!=old_hashes or meta.get('extraction_provenance')!=old_meta['extraction_provenance']:
        raise ValueError('Baseline binding or exact16-frame PTS/provenance changed')
    baseline.validate_provenance(meta['extraction_provenance'],row,context['identity'],context['config'])
    if meta.get('tubelet_evidence')!=tubelet_evidence(meta['extraction_provenance'],plan['geometry']):
        raise ValueError('Temporal tubelet frame/PTS evidence differs')
    temporal=np.load(directory/'feature.npy',allow_pickle=False);same=np.load(directory/'same_pass_mean.npy',allow_pickle=False)
    result=reconstruct(temporal,same,reference,config)
    if meta.get('reconstruction')!=result:raise ValueError('Saved reconstruction diagnostics differ from recomputation')
    return result


def save_entry(output,row,plan,context,full_plan,config,temporal,same,provenance,device):
    reference,old_meta,hashes=read_baseline(row,context,full_plan)
    if provenance!=old_meta['extraction_provenance']:raise ValueError('New decoded frames/provenance differ from baseline; no temporal resampling allowed')
    checks=reconstruct(temporal,same,reference,config)
    parent=output/row['split'];parent.mkdir(exist_ok=True);destination=parent/row['instance_id']
    if destination.exists():raise ValueError('Existing temporal entry is never overwritten')
    temporary=parent/('.partial-'+uuid.uuid4().hex[:12]);temporary.mkdir()
    np.save(temporary/'feature.npy',temporal,allow_pickle=False);np.save(temporary/'same_pass_mean.npy',same,allow_pickle=False)
    baseline._atomic_json(temporary/'metadata.json',dict(format=config['format'],instance=deepcopy(row),plan_sha256=plan['plan_sha256'],
        geometry=plan['geometry'],dtype='float32',feature_shape=config['expected_shape'],device=device,
        baseline_files_sha256=hashes,extraction_provenance=provenance,tubelet_evidence=tubelet_evidence(provenance,plan['geometry']),reconstruction=checks))
    baseline._atomic_json(temporary/'COMPLETED.json',dict(format=config['format'],instance_id=row['instance_id'],
        files_sha256={name:sha(temporary/name) for name in ('feature.npy','same_pass_mean.npy','metadata.json')}))
    verify_entry(temporary,row,plan,context,full_plan,config)
    os.rename(temporary,destination)
    return checks


def inventory(output,rows):
    result=baseline.cache_inventory(output,rows)
    pending=[str(p) for p in output.rglob('*') if '.pending-' in p.name or p.name.startswith('.partial-')]
    result['incomplete_transactions']=sorted(set(result['incomplete_transactions']+pending))
    return result


def report(config,output,rows,results):
    counts={s:dict(requested=config['counts'][s],completed=sum(r['split']==s and r['status'] in ('COMPLETED','REUSED','VERIFIED') for r in results),
        failed=sum(r['split']==s and r['status']=='FAILED' for r in results)) for s in config['counts']}
    state=inventory(output,rows)
    passed=all(v['completed']==v['requested'] and v['failed']==0 for v in counts.values()) and state['observed_entry_counts']==config['counts'] and not state['unexpected_cache_entries'] and not state['incomplete_transactions']
    return dict(status='PASS' if passed else 'FAILED',per_split_counts=counts,expected_feature_shape=config['expected_shape'],
        dtype='float32',tolerance=config['reconstruction'],output_directory=str(output),instances=results,
        failures=[r for r in results if r['status']=='FAILED'],training=False,classifier_execution=False,**state)


def extract_temporal_pilot():
    from assembly_dataset import AssemblyClipDataset
    config=policy();output=output_directory();output.mkdir(parents=True,exist_ok=True)
    results=[];model=None;data={};device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    with locked_baseline() as reader,baseline.resumable_run(output):
        context,full_plan,rows,grid,directory=load_setup(config)
        protection_path=output/'PROTECTED_INVENTORY.json'
        protected=read(protection_path) if protection_path.exists() else protected_snapshot(config,reader)
        check_protection(protected,config,reader);write_new(protection_path,protected)
        plan=temporal_plan(config,context,full_plan,rows,grid,protected);write_new(output/'TEMPORAL_PLAN.json',plan)
        missing=[]
        for row in rows:
            entry=output/row['split']/row['instance_id']
            if entry.exists():
                try:
                    checks=verify_entry(entry,row,plan,context,full_plan,config)
                    results.append(dict(instance_id=row['instance_id'],split=row['split'],status='REUSED',reconstruction=checks))
                except Exception as error:results.append(baseline._failure(row,error,'existing_temporal_cache'))
            else:missing.append(row)
        try:
            if missing:
                try:
                    model=TemporalVideoMAE(directory).to(device).eval()
                    if model.grid!=grid or model.backbone.provenance['checkpoint_files_sha256']!=context['identity']['checkpoint_files_sha256'] or any(p.requires_grad for p in model.parameters()):
                        raise ValueError('Loaded encoder checkpoint/grid/frozen state differs')
                    for split in ('train','val'):
                        subset=[r for r in missing if r['split']==split]
                        if subset:data[split]=AssemblyClipDataset(dict(fine_instances=subset),split)
                except Exception as error:
                    results.extend(baseline._failure(row,error,'encoder_setup') for row in missing);missing=[]
                index={'train':0,'val':0}
                for row in missing:
                    item=pixels=features=None;i=index[row['split']];index[row['split']]+=1
                    try:
                        item=data[row['split']][i]
                        if item['labels']!={k:row[k+'_id'] for k in ('verb','noun','action')}:raise ValueError('Dataset labels changed')
                        pixels=item['pixel_values'].unsqueeze(0).to(device)
                        with torch.inference_mode():features=model(pixels)
                        temporal=features['temporal_feature'].float().cpu().numpy()[0].copy()
                        same=features['same_pass_mean'].float().cpu().numpy()[0].copy()
                        checks=save_entry(output,row,plan,context,full_plan,config,temporal,same,item['provenance'],str(device))
                        results.append(dict(instance_id=row['instance_id'],split=row['split'],status='COMPLETED',reconstruction=checks))
                    except Exception as error:results.append(baseline._failure(row,error,'temporal_extraction'))
                    finally:del item,pixels,features
                    print(row['split']+' '+row['instance_id']+' | '+results[-1]['status'],flush=True)
        finally:
            del model;data.clear();gc.collect()
            if device.type=='cuda':torch.cuda.empty_cache()
        summary=report(config,output,rows,results);summary.update(geometry=grid,device=str(device))
        try:summary.update(check_protection(protected,config,reader))
        except Exception as error:summary['status']='FAILED';summary['protection_error']=str(error)
        baseline._atomic_json(output/'TEMPORAL_REPORT.json',summary)
    return summary


def verify_temporal_pilot():
    config=policy();output=output_directory();results=[]
    with locked_baseline() as reader,baseline.resumable_run(output,read_only=True):
        context,full_plan,rows,grid,_=load_setup(config)
        protected=read(output/'PROTECTED_INVENTORY.json');preservation=check_protection(protected,config,reader)
        expected=temporal_plan(config,context,full_plan,rows,grid,protected)
        if read(output/'TEMPORAL_PLAN.json')!=expected:raise ValueError('Temporal plan/identity differs')
        for row in rows:
            try:
                checks=verify_entry(output/row['split']/row['instance_id'],row,expected,context,full_plan,config)
                results.append(dict(instance_id=row['instance_id'],split=row['split'],status='VERIFIED',reconstruction=checks))
            except Exception as error:results.append(baseline._failure(row,error,'temporal_verification'))
        summary=report(config,output,rows,results);summary.update(preservation,geometry=grid,encoder_ran=False,video_decoding=False,files_written=False)
        summary.update(check_protection(protected,config,reader))
        return summary


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',required=True,choices=('extract-temporal-pilot','verify-temporal-pilot'))
    args=parser.parse_args(argv)
    try:
        result=extract_temporal_pilot() if args.stage=='extract-temporal-pilot' else verify_temporal_pilot()
    except Exception as error:result=dict(status='FAILED',error_type=type(error).__name__,error=str(error),training=False)
    print(json.dumps(result,indent=2,allow_nan=False));return 0 if result['status']=='PASS' else 1


if __name__=='__main__':raise SystemExit(main())
