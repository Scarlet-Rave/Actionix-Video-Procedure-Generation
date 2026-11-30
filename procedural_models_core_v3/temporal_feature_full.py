"""Manual full temporal cache, reusing the unchanged verified pilot semantics."""
import argparse
from contextlib import contextmanager
from datetime import datetime,timezone
import gc
import json
import os
from pathlib import Path
import re
import uuid
import numpy as np
import torch
from integrity import ROOT,read,sha,digest
import feature_extraction as baseline
import label_audit
import temporal_feature_pilot as pilot
from temporal_videomae import TemporalVideoMAE,infer_token_grid
from checkpoint_preprocessing import checkpoint_directory

COUNTS={'train':8417,'val':3493}
POLICY_FILE='TEMPORAL_FULL_POLICY.json'
EXTRA_PROTECTED=('temporal_videomae.py','temporal_feature_pilot.py','TEMPORAL_PILOT_POLICY.json','TEMPORAL_PILOT_README.md')
CONTROL_FILES={'FULL_EXTRACTION.lock','PROTECTED_INVENTORY.json','TEMPORAL_FULL_PLAN.json','ATTEMPTS.jsonl',
    'RECOVERY.jsonl','PROGRESS.json','REPORT.json','TEMPORAL_FULL_MANIFEST.json','TEMPORAL_FULL_MANIFEST.sha256.json'}
ENTRY_FILES={'feature.npy','same_pass_mean.npy','metadata.json','COMPLETED.json'}


def output_directory():return ROOT/'feature_caches/videomae_temporal_full'


def load_policy():
    value=read(ROOT/POLICY_FILE)
    if value['active'] or value['counts']!=COUNTS or value['expected_shape']!=[8,384] or value['cache_version']!='1.0.0':
        raise ValueError('Full temporal policy/counts/shape/version differs')
    if (value['reconstruction']['rtol'],value['reconstruction']['atol'])!=(1e-5,1e-6):raise ValueError('Reconstruction tolerance must remain1e-5/1e-6')
    return value


@contextmanager
def locked_pilot(config):
    # Hold this read-lock handle for inventory hashing too (Windows range locks).
    path=ROOT/config['pilot_directory']/'FULL_EXTRACTION.lock';handle=path.open('rb');locked=False
    try:
        handle.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBRLCK,1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(),fcntl.LOCK_SH|fcntl.LOCK_NB)
        locked=True;yield path.resolve(),handle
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


def snapshot(config,readers):
    result=dict(directories={},files={})
    for name in config['protected_directories']:
        root=(ROOT/name).resolve()
        if not root.is_relative_to(ROOT.resolve()):raise ValueError('Protected root escapes Core')
        files={}
        if root.exists():
            for path in sorted(root.rglob('*')):
                if path.is_symlink():raise ValueError('Protected tree symlink rejected: '+str(path))
                if path.is_file():
                    reader=next((r for r in readers if r[0]==path.resolve()),None)
                    files[path.relative_to(root).as_posix()]=[pilot.protected_sha(path,reader),path.stat().st_size]
        result['directories'][name]=dict(exists=root.exists(),files=files)
    for name in (*pilot.STATIC_PROTECTED,*EXTRA_PROTECTED):result['files'][name]=sha(ROOT/name)
    result['identity_sha256']=digest(result);return result


def check_protection(expected,config,readers):
    if digest({k:v for k,v in expected.items() if k!='identity_sha256'})!=expected['identity_sha256']:
        raise ValueError('Protected inventory identity corrupt')
    current=snapshot(config,readers)
    if current!=expected:
        changed=[]
        for name,old in expected['directories'].items():
            new=current['directories'].get(name,{})
            if old.get('exists')!=new.get('exists'):changed.append(name+' (existence)')
            a,b=old.get('files',{}),new.get('files',{})
            changed.extend(name+'/'+n for n in sorted(set(a)|set(b)) if a.get(n)!=b.get(n))
        changed.extend(n for n,v in expected['files'].items() if current['files'].get(n)!=v)
        raise ValueError('Protected baseline/pilot/classifier bytes changed: '+str(changed))
    return dict(original_vector_cache_byte_unchanged=True,temporal_pilot_byte_unchanged=True,v1_v2_code_results_unchanged=True)


def load_setup(config):
    context,full_plan,rows,taxonomy,_=label_audit.load_audit_context(baseline.DEFAULT_FULL_OUTPUT)
    counts={s:sum(r['split']==s for r in rows) for s in COUNTS}
    if counts!=COUNTS or len(rows)!=sum(COUNTS.values()):raise ValueError('Full baseline inventory must be exactly8417TRAIN/3493VAL')
    if full_plan['instances']!=[dict(instance_id=r['instance_id'],split=r['split']) for r in rows]:raise ValueError('Registered rows differ from baseline plan')
    label_audit.split_integrity(rows)
    for row in rows:label_audit.validate_labels(row,taxonomy)
    directory=checkpoint_directory(context['config'])
    if sha(directory/'config.json')!=context['identity']['checkpoint_files_sha256']['config.json']:raise ValueError('Checkpoint config SHA differs')
    grid=infer_token_grid(read(directory/'config.json'))
    if (grid['temporal_steps'],grid['spatial_height'],grid['spatial_width'],grid['hidden_size'])!=(8,14,14,384):raise ValueError('Verified temporal token geometry differs')
    return context,full_plan,rows,grid,directory


def validate_pilot(config,context,full_plan,grid):
    output=ROOT/config['pilot_directory'];plan=read(output/'TEMPORAL_PLAN.json');old_policy=read(ROOT/pilot.POLICY_FILE)
    rows=baseline.select_instances(context['manifest'],10,5)
    if plan['counts']!={'train':10,'val':5} or plan['instances']!=[dict(instance_id=r['instance_id'],split=r['split']) for r in rows]:raise ValueError('Verified pilot ownership/counts differ')
    if plan['baseline_identity']!=context['identity'] or plan['baseline_plan_sha256']!=full_plan['plan_sha256'] or plan['geometry']!=grid or plan['tolerance']!=config['reconstruction']:
        raise ValueError('Pilot/baseline/geometry/tolerance identity differs')
    if plan['policy_sha256']!=sha(ROOT/pilot.POLICY_FILE) or any(sha(ROOT/n)!=v for n,v in plan['code_sha256'].items()):raise ValueError('Pilot semantic code/policy changed')
    if digest({k:v for k,v in plan.items() if k!='plan_sha256'})!=plan['plan_sha256']:raise ValueError('Pilot plan hash corrupt')
    state=pilot.inventory(output,rows)
    if state['observed_entry_counts']!=plan['counts'] or state['unexpected_cache_entries'] or state['incomplete_transactions']:raise ValueError('Pilot cache is incomplete/unexpected')
    for row in rows:pilot.verify_entry(output/row['split']/row['instance_id'],row,plan,context,full_plan,old_policy)
    return dict(plan_sha256=plan['plan_sha256'],plan_file_sha256=sha(output/'TEMPORAL_PLAN.json'))


def make_plan(config,context,full_plan,rows,grid,protected,pilot_identity):
    plan=dict(format=config['format'],cache_version=config['cache_version'],counts=config['counts'],total_instances=len(rows),
        split_integrity=label_audit.split_integrity(rows),
        baseline_plan_sha256=full_plan['plan_sha256'],baseline_identity=context['identity'],verified_pilot=pilot_identity,
        geometry=grid,shape=config['expected_shape'],dtype='float32',tolerance=config['reconstruction'],
        policy_sha256=sha(ROOT/POLICY_FILE),protected_inventory_sha256=protected['identity_sha256'],
        code_sha256={name:sha(ROOT/name) for name in ('temporal_feature_full.py','temporal_videomae.py','temporal_feature_pilot.py')},
        instances=[dict(instance_id=r['instance_id'],split=r['split']) for r in rows])
    plan['plan_sha256']=digest(plan);return plan


def ensure_json(path,value):
    if path.exists():
        if read(path)!=value:raise ValueError('Immutable full temporal artifact differs: '+str(path))
    else:baseline._atomic_json(path,value)


def quarantine(output,path,reason,instance_id=None):
    """Move ONLY this full cache's own invalid/temp units; preserve forensics."""
    source=path.resolve();allowed=output.resolve();recovery=(ROOT/'temporal_full_recovery').resolve()
    if source==allowed or not source.is_relative_to(allowed) or path.is_symlink():raise ValueError('Unsafe recovery source rejected')
    if not recovery.is_relative_to(ROOT.resolve()):raise ValueError('Unsafe recovery destination')
    destination=recovery/uuid.uuid4().hex[:12];destination.mkdir(parents=True,exist_ok=False)
    target=(destination/'payload').resolve()
    if not target.is_relative_to(recovery):raise ValueError('Recovery path escaped intended directory')
    event=dict(original_relative_path=path.relative_to(output).as_posix(),instance_id=instance_id,reason=reason,
        quarantined_path=str(target),timestamp_utc=datetime.now(timezone.utc).isoformat())
    baseline._atomic_json(destination/'record.json',event)
    os.rename(source,target)
    with (output/'RECOVERY.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(event)+'\n');stream.flush()
    return event


def recover_incomplete(output):
    candidates=[]
    for path in sorted(output.rglob('*'),key=lambda p:len(p.parts)):
        if path.name.startswith('.partial-') or '.pending-' in path.name:
            if not any(path.is_relative_to(parent) for parent in candidates):candidates.append(path)
    return [quarantine(output,path,'interrupted uncommitted transaction') for path in candidates]


def safe_entry(output,row):
    path=output/row['split']/row['instance_id']
    if path.is_symlink() or not path.resolve().is_relative_to(output.resolve()):raise ValueError('Cache entry escapes the new full cache')
    return path


def verify_entry(output,row,plan,context,full_plan,config):
    path=safe_entry(output,row)
    if not path.is_dir() or {p.name for p in path.iterdir()}!=ENTRY_FILES or any(p.is_symlink() or not p.is_file() for p in path.iterdir()):
        raise ValueError('Missing/unexpected temporal entry payload files: '+row['instance_id'])
    return pilot.verify_entry(path,row,plan,context,full_plan,config)


def cache_inventory(output,rows):
    state=pilot.inventory(output,rows)
    for path in output.iterdir():
        if path.name in COUNTS and path.is_dir() and not path.is_symlink():continue
        if '.pending-' in path.name or path.name.startswith('.partial-'):continue
        if (path.name in CONTROL_FILES or re.fullmatch(r'RUN_[0-9a-f]{10}\.json',path.name)) and path.is_file() and not path.is_symlink():continue
        state['unexpected_cache_entries'].append(str(path))
    state['unexpected_cache_entries']=sorted(set(state['unexpected_cache_entries']))
    return state


def artifact_record(output,row):
    path=safe_entry(output,row);commit=read(path/'COMPLETED.json');meta=read(path/'metadata.json')
    return dict(instance_id=row['instance_id'],split=row['split'],labels={k:row[k+'_id'] for k in ('verb','noun','action')},
        source_sha256=row['source']['source_sha256'],annotation_sha256=row['annotation_sha256'],
        extraction_provenance_sha256=digest(meta['extraction_provenance']),files_sha256=commit['files_sha256'],
        completed_record_sha256=sha(path/'COMPLETED.json'))


def make_manifest(plan,records):
    value=dict(format=plan['format'],cache_version=plan['cache_version'],status='COMPLETE',plan_sha256=plan['plan_sha256'],
        counts=plan['counts'],total_instances=sum(plan['counts'].values()),shape=plan['shape'],dtype=plan['dtype'],
        geometry=plan['geometry'],tolerance=plan['tolerance'],baseline_identity=plan['baseline_identity'],
        split_integrity=plan['split_integrity'],
        baseline_plan_sha256=plan['baseline_plan_sha256'],verified_pilot=plan['verified_pilot'],
        protected_inventory_sha256=plan['protected_inventory_sha256'],instances=records)
    value['artifact_sha256']=digest(value);return value


def summary(config,output,rows,results):
    counts={}
    for split,n in config['counts'].items():
        selected=[r for r in results if r['split']==split]
        counts[split]=dict(requested=n,completed=sum(r['status'] in ('COMPLETED','SKIPPED','VERIFIED') for r in selected),
            skipped=sum(r['status']=='SKIPPED' for r in selected),newly_completed=sum(r['status']=='COMPLETED' for r in selected),
            failed=sum(r['status']=='FAILED' for r in selected))
        counts[split]['pending']=n-counts[split]['completed']-counts[split]['failed']
    complete=all(v['completed']==v['requested'] and v['failed']==0 for v in counts.values())
    return dict(status='PASS' if complete else 'INCOMPLETE',format=config['format'],cache_version=config['cache_version'],
        counts=counts,requested_total=sum(config['counts'].values()),completed_total=sum(v['completed'] for v in counts.values()),
        skipped_total=sum(v['skipped'] for v in counts.values()),failed_total=sum(v['failed'] for v in counts.values()),
        feature_shape=config['expected_shape'],dtype='float32',output_directory=str(output),
        tolerance=config['reconstruction'],failures=[r for r in results if r['status']=='FAILED'],training=False,classifier_execution=False)


def failed(row,error,stage):
    return dict(instance_id=row['instance_id'],split=row['split'],status='FAILED',stage=stage,error_type=type(error).__name__,error=str(error))


def final_checks(state,output,rows):
    inventory=cache_inventory(output,rows);state.update(inventory)
    if state['status']!='PASS' or inventory['observed_entry_counts']!=COUNTS or inventory['unexpected_cache_entries'] or inventory['incomplete_transactions']:
        state['status']='FAILED'
    return state


def extract_temporal_full():
    from assembly_dataset import AssemblyClipDataset
    config=load_policy();output=output_directory();output.mkdir(parents=True,exist_ok=True)
    model=None;datasets={};results=[];records={};device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    with pilot.locked_baseline() as baseline_reader,locked_pilot(config) as pilot_reader,baseline.resumable_run(output):
        readers=(baseline_reader,pilot_reader);recovery_events=recover_incomplete(output)
        context,full_plan,rows,grid,directory=load_setup(config);pilot_identity=validate_pilot(config,context,full_plan,grid)
        protected_path=output/'PROTECTED_INVENTORY.json'
        protected=read(protected_path) if protected_path.exists() else snapshot(config,readers)
        check_protection(protected,config,readers);ensure_json(protected_path,protected)
        plan=make_plan(config,context,full_plan,rows,grid,protected,pilot_identity);ensure_json(output/'TEMPORAL_FULL_PLAN.json',plan)
        state=cache_inventory(output,rows)
        if state['unexpected_cache_entries']:raise ValueError('Unexpected full temporal entries: '+str(state['unexpected_cache_entries']))
        journal=(output/'ATTEMPTS.jsonl').open('a',encoding='utf-8')
        def record(value):
            results.append(value);journal.write(json.dumps(value,allow_nan=False)+'\n');journal.flush()
            if len(results)%25==0 or value['status']=='FAILED' or len(results)==len(rows):
                progress=summary(config,output,rows,results);progress['status']='RUNNING'
                baseline._atomic_json(output/'PROGRESS.json',progress)
                print(f'[{len(results)}/{len(rows)}] {value["split"]} {value["instance_id"]} | {value["status"]}',flush=True)
        try:
            missing=[]
            for row in rows:
                entry=safe_entry(output,row)
                if entry.exists():
                    try:
                        verify_entry(output,row,plan,context,full_plan,config)
                        records[row['instance_id']]=artifact_record(output,row)
                    except Exception as error:
                        recovery_events.append(quarantine(output,entry,'invalid previous entry: '+str(error),row['instance_id']));missing.append(row)
                    else:record(dict(instance_id=row['instance_id'],split=row['split'],status='SKIPPED',verified=True))
                else:missing.append(row)
            if missing:
                try:
                    model=TemporalVideoMAE(directory).to(device).eval()
                    if model.grid!=grid or model.backbone.provenance['checkpoint_files_sha256']!=context['identity']['checkpoint_files_sha256'] or any(p.requires_grad for p in model.parameters()):
                        raise ValueError('Frozen encoder checkpoint/grid identity differs')
                    for split in COUNTS:
                        subset=[r for r in missing if r['split']==split]
                        if subset:datasets[split]=AssemblyClipDataset(dict(fine_instances=subset),split)
                except Exception as error:
                    for row in missing:record(failed(row,error,'encoder_setup'))
                    missing=[]
                indices={s:0 for s in COUNTS}
                for row in missing:
                    item=pixels=encoded=None;index=indices[row['split']];indices[row['split']]+=1
                    try:
                        item=datasets[row['split']][index]
                        if item['labels']!={k:row[k+'_id'] for k in ('verb','noun','action')}:raise ValueError('Dataset labels changed')
                        pixels=item['pixel_values'].unsqueeze(0).to(device)
                        with torch.inference_mode():encoded=model(pixels)
                        temporal=encoded['temporal_feature'].float().cpu().numpy()[0].copy();mean=encoded['same_pass_mean'].float().cpu().numpy()[0].copy()
                        checks=pilot.save_entry(output,row,plan,context,full_plan,config,temporal,mean,item['provenance'],str(device))
                        verify_entry(output,row,plan,context,full_plan,config)
                        records[row['instance_id']]=artifact_record(output,row)
                        value=dict(instance_id=row['instance_id'],split=row['split'],status='COMPLETED',reconstruction=checks)
                    except Exception as error:value=failed(row,error,'temporal_extraction')
                    finally:del item,pixels,encoded
                    record(value)
        finally:
            journal.close();del model;datasets.clear();gc.collect()
            if device.type=='cuda':torch.cuda.empty_cache()
        state=final_checks(summary(config,output,rows,results),output,rows)
        state.update(device=str(device),geometry=grid,recovery_events=recovery_events,instances=results,plan_sha256=plan['plan_sha256'],split_integrity=plan['split_integrity'])
        try:state.update(check_protection(protected,config,readers))
        except Exception as error:state['status']='FAILED';state['protection_error']=str(error)
        if state['status']=='PASS':
            try:
                manifest=make_manifest(plan,[records[r['instance_id']] for r in rows]);ensure_json(output/'TEMPORAL_FULL_MANIFEST.json',manifest)
                checksum=dict(file='TEMPORAL_FULL_MANIFEST.json',sha256=sha(output/'TEMPORAL_FULL_MANIFEST.json'),artifact_sha256=manifest['artifact_sha256'])
                ensure_json(output/'TEMPORAL_FULL_MANIFEST.sha256.json',checksum);state['manifest']=checksum
            except Exception as error:state['status']='FAILED';state['manifest_error']=str(error)
        baseline._atomic_json(output/'REPORT.json',state)
        baseline._atomic_json(output/('RUN_'+uuid.uuid4().hex[:10]+'.json'),state)
        return state


def verify_temporal_full():
    config=load_policy();output=output_directory();results=[];records=[]
    with pilot.locked_baseline() as baseline_reader,locked_pilot(config) as pilot_reader,baseline.resumable_run(output,read_only=True):
        readers=(baseline_reader,pilot_reader)
        context,full_plan,rows,grid,_=load_setup(config);pilot_identity=validate_pilot(config,context,full_plan,grid)
        protected=read(output/'PROTECTED_INVENTORY.json');preservation=check_protection(protected,config,readers)
        plan=make_plan(config,context,full_plan,rows,grid,protected,pilot_identity)
        if read(output/'TEMPORAL_FULL_PLAN.json')!=plan:raise ValueError('Full temporal plan/identity differs')
        for index,row in enumerate(rows,1):
            try:
                checks=verify_entry(output,row,plan,context,full_plan,config)
                records.append(artifact_record(output,row));value=dict(instance_id=row['instance_id'],split=row['split'],status='VERIFIED',reconstruction=checks)
            except Exception as error:value=failed(row,error,'verification')
            results.append(value)
            if index%250==0 or index==len(rows):print(f'Verified {index}/{len(rows)} temporal entries',flush=True)
        state=final_checks(summary(config,output,rows,results),output,rows)
        state.update(preservation,geometry=grid,encoder_ran=False,video_decoding=False,files_written=False,plan_sha256=plan['plan_sha256'],split_integrity=plan['split_integrity'])
        state.update(check_protection(protected,config,readers))
        if state['status']=='PASS':
            expected=make_manifest(plan,records);actual=read(output/'TEMPORAL_FULL_MANIFEST.json');checksum=read(output/'TEMPORAL_FULL_MANIFEST.sha256.json')
            if actual!=expected or checksum!=dict(file='TEMPORAL_FULL_MANIFEST.json',sha256=sha(output/'TEMPORAL_FULL_MANIFEST.json'),artifact_sha256=expected['artifact_sha256']):
                raise ValueError('Frozen full temporal manifest/hash differs from verified entries')
            state['manifest']=checksum
        return state


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',required=True,choices=('extract-temporal-full','verify-temporal-full'))
    args=parser.parse_args(argv)
    try:state=extract_temporal_full() if args.stage=='extract-temporal-full' else verify_temporal_full()
    except Exception as error:state=dict(status='FAILED',error_type=type(error).__name__,error=str(error),training=False)
    print(json.dumps({k:v for k,v in state.items() if k!='instances'},indent=2,allow_nan=False))
    return 0 if state['status']=='PASS' else 1


if __name__=='__main__':raise SystemExit(main())
