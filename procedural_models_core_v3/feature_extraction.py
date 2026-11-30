"""Manual Core V3 pilot/full feature extraction and read-only cache verification."""
import argparse
from contextlib import contextmanager, nullcontext
from copy import deepcopy
import gc
import json
import math
import os
from pathlib import Path
import traceback
import uuid
import numpy as np
from integrity import ROOT, read, sha, digest, write_new, assert_ownership

FORMAT = 'CORE_V3_VIDEOMAE_FINE_PILOT_V1'
DEFAULT_OUTPUT = ROOT / 'feature_caches/videomae_pilot'
LIMITS = {'train':10, 'val':5}
FULL_FORMAT = 'CORE_V3_VIDEOMAE_FINE_FULL_V1'
FULL_COUNTS = {'train':8417, 'val':3493}
DEFAULT_FULL_OUTPUT = ROOT / 'feature_caches/videomae_full'


def select_instances(manifest, train_count=10, val_count=5):
    """First rows in the locked manifest's existing order, without resampling."""
    selected=[]
    for split,count in (('train',train_count),('val',val_count)):
        if type(count) is not int or not 1 <= count <= LIMITS[split]:
            raise ValueError(f'Pilot {split} count must be 1..{LIMITS[split]}; use extract-all for the full registered set')
        candidates=[r for r in manifest['fine_instances'] if r['split']==split]
        if len(candidates)<count:
            raise ValueError(f'Insufficient registered {split} instances: requested={count}, available={len(candidates)}')
        selected.extend(deepcopy(candidates[:count]))
    validate_selected(selected)
    return selected


def validate_selected(selected):
    ids=[r['instance_id'] for r in selected]
    if len(ids)!=len(set(ids)):
        raise ValueError('Duplicate pilot instance IDs')
    for row in selected:
        if row['view']!='C10095_rgb' or row['source']['view']!='C10095_rgb':
            raise ValueError('Pilot supports C10095_rgb only')
        identity=row['instance_id']
        if len(identity)!=64 or any(c not in '0123456789abcdef' for c in identity):
            raise ValueError('Unsafe/non-SHA instance ID: '+identity)
    assert_ownership([dict(recording_id=r['recording_id'],split=r['split'],source_sha256=r['source']['source_sha256']) for r in selected])


def load_context():
    """Integrity and metadata checks, never loads the encoder or decodes media."""
    from pretraining_preparation import readiness
    from checkpoint_preprocessing import configured_preprocessor, checkpoint_directory
    readiness(verify_encoder=False)
    config=read(ROOT/'CONFIG.json');manifest=read(ROOT/'LOCAL_DATA_MANIFEST.json')
    _,preprocessing=configured_preprocessor(config)
    identity=dict(generation=config['generation'],manifest_sha256=sha(ROOT/'LOCAL_DATA_MANIFEST.json'),
        split_lock_sha256=sha(ROOT/'SPLIT_LOCK.json'),config_sha256=sha(ROOT/'CONFIG.json'),
        implementation_lock_sha256=sha(ROOT/'IMPLEMENTATION_LOCK.json'),
        checkpoint_files_sha256=config['backbone']['checkpoint_files_sha256'],
        preprocessing_sha256=preprocessing['identity_sha256'],feature_backbone='VideoMAE-S/16',
        feature_dimension=384,frames=16,batch_size=1,feature_dtype='float32',
        pooling='encoder last_hidden_state float32 mean over tokens; no SSV2 head')
    return dict(config=config,manifest=manifest,identity=identity,checkpoint_directory=checkpoint_directory(config))


def make_plan(context,train_count=10,val_count=5):
    rows=select_instances(context['manifest'],train_count,val_count)
    plan=dict(format=FORMAT,identity=context['identity'],selection='first registered instances in manifest order',
        counts=dict(train=train_count,val=val_count),
        instances=[dict(instance_id=r['instance_id'],split=r['split']) for r in rows])
    plan['plan_sha256']=digest(plan)
    return plan,rows


def make_full_plan(context):
    """All and only the registered TRAIN/VAL rows; no count overrides."""
    original=context['manifest']['fine_instances']
    if any(r['split'] not in FULL_COUNTS for r in original):
        raise ValueError('Full extraction excludes non-TRAIN/VAL instances')
    rows=[]
    for split,count in FULL_COUNTS.items():
        selected=[r for r in original if r['split']==split]
        if len(selected)!=count:
            raise ValueError(f'Full {split} count must be exactly {count}; found {len(selected)}')
        rows.extend(deepcopy(selected))
    validate_selected(rows)
    plan=dict(format=FULL_FORMAT,identity=context['identity'],selection='all registered TRAIN then VAL instances in manifest order',
        counts=FULL_COUNTS.copy(),instances=[dict(instance_id=r['instance_id'],split=r['split']) for r in rows])
    plan['plan_sha256']=digest(plan)
    return plan,rows


def output_directory(value):
    root=(ROOT/'feature_caches').resolve();path=Path(value).resolve()
    if path==root or not path.is_relative_to(root):
        raise ValueError('Output must be a dedicated subdirectory of Core V3/feature_caches, separate from source videos')
    return path


def _atomic_json(path,value):
    temp=path.with_name(path.name+'.pending-'+uuid.uuid4().hex)
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(temp,path)


@contextmanager
def exclusive_run(output):
    path=output/'EXTRACTION_RUNNING.lock'
    try:
        handle=path.open('x',encoding='utf-8')
    except FileExistsError as error:
        raise ValueError('Pilot output is locked by an active/interrupted extraction; no concurrent writer permitted: '+str(path)) from error
    try:
        with handle:handle.write(str(os.getpid()))
        yield
    finally:
        path.unlink()


@contextmanager
def resumable_run(output,read_only=False):
    """Kernel-owned lock: killed processes release it; the lock file may persist.

    Never unlink this file: doing so could let two processes lock different inodes.
    Verification opens it read-only and holds a shared lock throughout the audit.
    """
    path=output/'FULL_EXTRACTION.lock'
    handle=path.open('rb' if read_only else 'a+b')
    locked=False
    try:
        if not read_only:
            handle.seek(0,os.SEEK_END)
            if handle.tell()==0:handle.write(b'0');handle.flush()
        handle.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(handle.fileno(),msvcrt.LK_NBRLCK if read_only else msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(),(fcntl.LOCK_SH if read_only else fcntl.LOCK_EX)|fcntl.LOCK_NB)
            locked=True
        except OSError as error:
            raise ValueError('Full cache is busy; another extraction/verification holds the OS lock') from error
        yield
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


def validate_provenance(provenance,row,identity,config):
    from assembly_dataset import clip_times
    for key in ('instance_id','recording_id','annotation_sha256','view'):
        if provenance.get(key)!=row[key]:raise ValueError('Extraction provenance differs: '+key)
    if provenance.get('source_sha256')!=row['source']['source_sha256'] or provenance.get('preprocessing_sha256')!=identity['preprocessing_sha256']:
        raise ValueError('Extraction source/preprocessing identity differs')
    lo,hi,_=clip_times(row,seconds=config['clips']['seconds'],count=16)
    if provenance.get('clip')!=[lo,hi]:raise ValueError('Extraction clip bounds differ from labelled interval')
    pts=provenance.get('decoded_pts',[]);padding=provenance.get('padding',[])
    if len(pts)!=16 or len(padding)!=16 or any(type(p) is not bool for p in padding):
        raise ValueError('Expected 16 decoded PTS and padding flags')
    if any(not isinstance(t,(int,float)) or not math.isfinite(t) or not lo<=t<hi for t in pts) or any(a>b for a,b in zip(pts,pts[1:])):
        raise ValueError('Decoded PTS invalid/outside labelled clip/nonchronological')


def verify_entry(directory,row,plan,context):
    """Verify transaction and binding before reading finite float32 data, no encoder."""
    commit=read(directory/'COMPLETED.json')
    if commit.get('format')!=plan['format'] or commit.get('instance_id')!=row['instance_id']:
        raise ValueError('Invalid cache completion record')
    for name in ('metadata.json','feature.npy'):
        path=directory/name
        if not path.is_file() or path.is_symlink() or sha(path)!=commit['files_sha256'].get(name):
            raise ValueError('Cache file missing/SHA mismatch: '+name)
    meta=read(directory/'metadata.json')
    if meta.get('format')!=plan['format'] or meta.get('instance')!=row or meta.get('identity')!=context['identity'] or meta.get('plan_sha256')!=plan['plan_sha256']:
        raise ValueError('Cached instance/config/checkpoint/split/preprocessing identity differs')
    if meta.get('feature_shape')!=[384] or meta.get('dtype')!='float32' or meta.get('status')!='COMPLETED':
        raise ValueError('Invalid cached feature metadata')
    validate_provenance(meta['extraction_provenance'],row,context['identity'],context['config'])
    feature=np.load(directory/'feature.npy',allow_pickle=False)
    if feature.shape!=(384,) or feature.dtype!=np.dtype('float32') or not np.isfinite(feature).all():
        raise ValueError('Expected finite float32 feature shape [384]')
    return meta


def save_entry(output,row,plan,context,feature,provenance,device):
    validate_provenance(provenance,row,context['identity'],context['config'])
    if feature.shape!=(384,) or feature.dtype!=np.float32 or not np.isfinite(feature).all():
        raise ValueError('Encoder must return a finite float32 [384] feature')
    parent=output/row['split'];parent.mkdir(exist_ok=True)
    destination=parent/row['instance_id']
    if destination.exists():raise ValueError('Existing cache is never overwritten: '+str(destination))
    # Short transaction names stay below Windows MAX_PATH in the default folder.
    temporary=parent/('.partial-'+uuid.uuid4().hex);temporary.mkdir()
    np.save(temporary/'feature.npy',feature,allow_pickle=False)
    meta=dict(format=plan['format'],status='COMPLETED',instance=deepcopy(row),identity=context['identity'],
        plan_sha256=plan['plan_sha256'],feature_shape=[384],dtype='float32',device=device,
        extraction_provenance=provenance)
    _atomic_json(temporary/'metadata.json',meta)
    _atomic_json(temporary/'COMPLETED.json',dict(format=plan['format'],instance_id=row['instance_id'],
        files_sha256={name:sha(temporary/name) for name in ('feature.npy','metadata.json')}))
    verify_entry(temporary,row,plan,context)
    os.rename(temporary,destination)  # Only complete, verified entries become visible.


def _summary(plan,output,results,device,peak=None,reserved=None):
    counts={}
    for split in ('train','val'):
        values=[r for r in results if r['split']==split]
        counts[split]=dict(requested=plan['counts'][split],completed=sum(r['status'] in ('COMPLETED','REUSED','VERIFIED') for r in values),
            failed=sum(r['status']=='FAILED' for r in values),reused=sum(r['status']=='REUSED' for r in values))
    completed=sum(r['completed'] for r in counts.values());failed=sum(r['failed'] for r in counts.values())
    return dict(status='PASS' if failed==0 and completed==len(plan['instances']) else 'FAILED',format=plan['format'],
        device=device,instances_requested=len(plan['instances']),instances_completed=completed,instances_failed=failed,
        feature_shape=[completed,384],per_instance_feature_shape=[384],feature_dtype='float32',
        output_directory=str(output),per_split_counts=counts,gpu_peak_allocated_bytes=peak,gpu_peak_reserved_bytes=reserved,
        plan_sha256=plan['plan_sha256'],failures=[r for r in results if r['status']=='FAILED'],instances=results,training=False)


def _failure(row,error,stage):
    return dict(instance_id=row['instance_id'],split=row['split'],status='FAILED',stage=stage,
        error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc())


def extract_pilot(output=DEFAULT_OUTPUT,train_count=10,val_count=5):
    """Only manual invocation may reach the decoder/model. No automatic retries."""
    context=load_context();plan,rows=make_plan(context,train_count,val_count)
    return _extract_plan(output,context,plan,rows)


def extract_all(output=DEFAULT_FULL_OUTPUT):
    context=load_context();plan,rows=make_full_plan(context)
    if Path(output).resolve().is_relative_to(DEFAULT_OUTPUT.resolve()):
        raise ValueError('Full extraction must use a separate output directory from the pilot')
    return _extract_plan(output,context,plan,rows,full=True)


def cache_inventory(output,rows):
    """Count final entries, diagnose extras and retain uncommitted transactions."""
    unexpected=[];incomplete=[];observed={}
    for split in ('train','val'):
        expected={r['instance_id'] for r in rows if r['split']==split}
        parent=output/split;entries=[]
        if parent.exists():
            for path in parent.iterdir():
                if path.name.startswith('.partial-'):
                    incomplete.append(str(path));continue
                entries.append(path.name)
                if path.name not in expected or not path.is_dir() or path.is_symlink():unexpected.append(str(path))
        observed[split]=len(entries)
    return dict(observed_entry_counts=observed,unexpected_cache_entries=sorted(unexpected),
        incomplete_transactions=sorted(incomplete))


def _extract_plan(output,context,plan,rows,full=False):
    import torch
    from assembly_dataset import AssemblyClipDataset
    from videomae_model import VideoMAESmall
    output=output_directory(output)
    opposite_plan=output/('PILOT_PLAN.json' if full else 'FULL_PLAN.json')
    if opposite_plan.exists():raise ValueError('Pilot and full cache directories must remain separate')
    output.mkdir(parents=True,exist_ok=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    results=[];model=None;datasets={};peak=reserved=None;cuda_measuring=False
    prefix='FULL' if full else 'PILOT'
    guard=resumable_run(output) if full else exclusive_run(output)
    with guard, ((output/'FULL_ATTEMPTS.jsonl').open('a',encoding='utf-8') if full else nullcontext(None)) as journal:
        write_new(output/(prefix+'_PLAN.json'),plan)  # Refuse mixing plans/checkpoints.
        if full and cache_inventory(output,rows)['unexpected_cache_entries']:
            raise ValueError('Unexpected full cache entries: '+str(cache_inventory(output,rows)['unexpected_cache_entries']))
        def record(value):
            results.append(value)
            if full:
                journal.write(json.dumps(value,allow_nan=False)+'\n');journal.flush()
            if not full or len(results)%25==0 or value['status']=='FAILED' or len(results)==len(rows):
                report=_summary(plan,output,results,str(device))
                if full:
                    report.pop('instances');report['status']='IN_PROGRESS'
                _atomic_json(output/(prefix+('_PROGRESS.json' if full else '_REPORT.json')),report)
                print(f'[{len(results)}/{len(rows)}] {value["split"]} {value["instance_id"]} | {value["status"]}',flush=True)
        if full:
            print(f'Full extraction: {plan["counts"]["train"]} TRAIN + {plan["counts"]["val"]} VAL; device={device}; verifying caches...',flush=True)
        missing=[]
        for row in rows:
            entry=output/row['split']/row['instance_id']
            if entry.exists():
                try:
                    verify_entry(entry,row,plan,context)
                    value=dict(instance_id=row['instance_id'],split=row['split'],status='REUSED',verified=True)
                except Exception as error:value=_failure(row,error,'existing_cache_verification')
                record(value)
            else:missing.append(row)
        try:
            if missing:
                try:
                    if device.type=='cuda':
                        torch.cuda.reset_peak_memory_stats(device);cuda_measuring=True
                    model=VideoMAESmall(context['checkpoint_directory']).to(device).eval()
                    if model.encoder.training or any(p.requires_grad for p in model.encoder.parameters()):
                        raise ValueError('VideoMAE encoder must remain frozen and in eval mode')
                    if model.provenance.get('checkpoint_files_sha256')!=context['identity']['checkpoint_files_sha256']:
                        raise ValueError('Loaded encoder checkpoint differs from pinned pilot identity')
                    for split in ('train','val'):
                        subset=[r for r in missing if r['split']==split]
                        if subset:
                            datasets[split]=AssemblyClipDataset(dict(fine_instances=subset),split)
                except Exception as error:
                    for row in missing:record(_failure(row,error,'encoder_or_dataset_setup'))
                    missing=[]
                indices={'train':0,'val':0}
                for row in missing:
                    index=indices[row['split']];indices[row['split']]+=1
                    item=pixels=features=None
                    try:
                        item=datasets[row['split']][index]
                        pixels=item['pixel_values'].unsqueeze(0).to(device)
                        if tuple(pixels.shape)!=(1,16,3,224,224):raise ValueError('Expected batch [1,16,3,224,224]')
                        if item['labels']!={k:row[k+'_id'] for k in ('action','verb','noun')}:
                            raise ValueError('Dataset labels differ from selected instance')
                        with torch.inference_mode():features=model(pixels)
                        if tuple(features.shape)!=(1,384):raise ValueError('Encoder output must have shape [1,384]')
                        feature=features.detach().to(device='cpu',dtype=torch.float32).numpy()[0].copy()
                        save_entry(output,row,plan,context,feature,item['provenance'],str(device))
                        value=dict(instance_id=row['instance_id'],split=row['split'],status='COMPLETED',verified=True)
                    except Exception as error:
                        value=_failure(row,error,'instance_extraction')
                    finally:
                        del item,pixels,features
                    record(value)
        finally:
            if cuda_measuring:
                peak=int(torch.cuda.max_memory_allocated(device));reserved=int(torch.cuda.max_memory_reserved(device))
            del model
            datasets.clear();gc.collect()
            if device.type=='cuda':torch.cuda.empty_cache()
        report=_summary(plan,output,results,str(device),peak,reserved)
        if full:
            report.update(cache_inventory(output,rows))
            if report['unexpected_cache_entries'] or report['observed_entry_counts']!=FULL_COUNTS:report['status']='FAILED'
            progress={k:v for k,v in report.items() if k!='instances'}
            _atomic_json(output/'FULL_PROGRESS.json',progress)
            _atomic_json(output/('FULL_RUN_'+uuid.uuid4().hex[:12]+'.json'),report)
        _atomic_json(output/(prefix+'_REPORT.json'),report)
    return report


def verify_pilot(output=DEFAULT_OUTPUT,train_count=10,val_count=5):
    """Read saved arrays/metadata only; never imports or constructs an encoder."""
    context=load_context();plan,rows=make_plan(context,train_count,val_count)
    output=output_directory(output)
    if (output/'EXTRACTION_RUNNING.lock').exists():raise ValueError('Extraction is active/interrupted; cannot certify an unfinished pilot')
    if read(output/'PILOT_PLAN.json')!=plan:raise ValueError('Saved pilot plan differs from current locked selection/identity')
    results=[];devices=set()
    for row in rows:
        try:
            meta=verify_entry(output/row['split']/row['instance_id'],row,plan,context)
            devices.add(meta['device'])
            results.append(dict(instance_id=row['instance_id'],split=row['split'],status='VERIFIED'))
        except Exception as error:results.append(_failure(row,error,'cache_verification'))
    result=_summary(plan,output,results,sorted(devices))
    result.update(encoder_ran=False,video_decoding=False,files_written=False)
    return result


def verify_all(output=DEFAULT_FULL_OUTPUT):
    """Read-only, exact full cardinality and source-bound cache validation."""
    context=load_context();plan,rows=make_full_plan(context)
    output=output_directory(output)
    with resumable_run(output,read_only=True):
        if read(output/'FULL_PLAN.json')!=plan:raise ValueError('Saved full plan differs from locked registered instances/identity')
        results=[];devices=set()
        for index,row in enumerate(rows,1):
            try:
                meta=verify_entry(output/row['split']/row['instance_id'],row,plan,context)
                devices.add(meta['device'])
                results.append(dict(instance_id=row['instance_id'],split=row['split'],status='VERIFIED'))
            except Exception as error:results.append(_failure(row,error,'cache_verification'))
            if index%250==0 or index==len(rows):print(f'Verified {index}/{len(rows)} cache entries',flush=True)
        report=_summary(plan,output,results,sorted(devices))
        report.update(cache_inventory(output,rows))
        if report['unexpected_cache_entries'] or report['observed_entry_counts']!=FULL_COUNTS:report['status']='FAILED'
        if any(report['per_split_counts'][s]['completed']!=n for s,n in FULL_COUNTS.items()):report['status']='FAILED'
        report.update(encoder_ran=False,video_decoding=False,files_written=False)
        return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',required=True,choices=('extract-pilot','verify-pilot','extract-all','verify-all'))
    parser.add_argument('--train-count',type=int,default=None,help='Pilot only: 1..10, default10')
    parser.add_argument('--val-count',type=int,default=None,help='Pilot only: 1..5, default5')
    parser.add_argument('--output-dir',type=Path,default=None)
    args=parser.parse_args(argv)
    try:
        if args.stage in ('extract-all','verify-all'):
            if args.train_count is not None or args.val_count is not None:raise ValueError('Full stages require exactly 8417 TRAIN + 3493 VAL; count overrides are forbidden')
            operation=extract_all if args.stage=='extract-all' else verify_all
            result=operation(args.output_dir or DEFAULT_FULL_OUTPUT)
        else:
            operation=extract_pilot if args.stage=='extract-pilot' else verify_pilot
            result=operation(args.output_dir or DEFAULT_OUTPUT,args.train_count if args.train_count is not None else 10,args.val_count if args.val_count is not None else 5)
    except Exception as error:
        result=dict(status='BLOCKED',error_type=type(error).__name__,error=str(error),training=False)
    # Detailed per-instance results remain in FULL_REPORT.json. Avoid flooding
    # the terminal with11910 success records; failures are always included.
    display={k:v for k,v in result.items() if k!='instances'} if args.stage.endswith('-all') else result
    print(json.dumps(display,indent=2,allow_nan=False))
    return 0 if result['status']=='PASS' else 1


if __name__=='__main__':raise SystemExit(main())
