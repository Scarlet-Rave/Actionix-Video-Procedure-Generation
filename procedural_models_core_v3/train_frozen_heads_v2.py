"""Manual V2 experiment: sequential independent heads, immutable V1 comparison."""
import argparse
from datetime import datetime,timezone
import gc
import json
from pathlib import Path
import uuid
import torch
from integrity import ROOT,read,sha
import feature_extraction as cache_utils
import train_frozen_heads as v1
from frozen_classifier import seed_everything,head_metrics
from frozen_classifier_v2 import IndependentHead,make_loader,head_loss,compare_to_v1

FORMAT='CORE_V3_FROZEN_INDEPENDENT_HEADS_V2'
POLICY_FILE='FROZEN_HEADS_V2_POLICY.json'
BASELINE_FILE='FROZEN_HEADS_V2_V1_BASELINE.json'
OUTPUT_ROOT=ROOT/'classifier_runs_v2'
KINDS=('verb','noun','action')


def validate_baseline(baseline):
    if baseline.get('format')!='CORE_V3_V2_LOCKED_V1_BASELINE_V1':raise ValueError('Missing locked V1 baseline')
    for path,expected in baseline['protected_v1_files_sha256'].items():
        if sha(path)!=expected:raise ValueError('Locked V1 artifact changed: '+path)
    if sha(ROOT/'FROZEN_HEADS_CLASS_MAP.json')!=baseline['class_map_sha256']:raise ValueError('V1/V2 mapping changed')
    return baseline


def load_v2_data():
    policy=read(ROOT/POLICY_FILE);baseline=validate_baseline(read(ROOT/BASELINE_FILE))
    if policy['active'] or policy['head_sizes']!={'verb':24,'noun':74,'action':320}:
        raise ValueError('V2 must remain inactive with unchanged24/74/320 mappings')
    if (policy['learning_rate'],policy['weight_decay'],policy['max_epochs'],policy['early_stopping_patience'],policy['seed'])!=(.001,.0001,30,5,42):
        raise ValueError('Frozen V2 training policy differs')
    # Reuse only V1's read-only data verification, never its model/train/evaluate.
    # Full preflight is small (~18MiB vectors) and keeps smoke/real identities equal.
    _,mapping,data,base_identity=v1.load_cached_data(smoke=False)
    if base_identity!=baseline['identity']:raise ValueError('V2 data differs from the locked V1 evaluation cache/split/code identity')
    if {k:len(mapping['heads'][k]['local_to_official']) for k in KINDS}!=policy['head_sizes']:
        raise ValueError('V2 class-map output dimensions differ')
    identity=dict(format=FORMAT,verified_v1_cache_identity=base_identity,class_map_sha256=baseline['class_map_sha256'],
        v2_policy_sha256=sha(ROOT/POLICY_FILE),v1_baseline_lock_sha256=sha(ROOT/BASELINE_FILE),
        v2_code_sha256={name:sha(ROOT/name) for name in ('frozen_classifier_v2.py','train_frozen_heads_v2.py')},no_leakage=base_identity['no_leakage'])
    return policy,mapping,data,identity,baseline


def new_run(smoke):
    parent=OUTPUT_ROOT/('smoke' if smoke else 'train');parent.mkdir(parents=True,exist_ok=True)
    run=parent/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8])
    run.mkdir();return run


def save_checkpoint(path,model,kind,identity,mapping,policy,smoke,epoch,score):
    v1._atomic_checkpoint(path,dict(format=FORMAT,kind=kind,run_kind='smoke' if smoke else 'train',epoch=epoch,
        validation_macro_f1=score,identity=identity,mapping=mapping['heads'][kind],policy=policy,
        model_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}))


def load_checkpoint(path,kind,identity,mapping,policy,allow_smoke=False):
    payload=torch.load(path,map_location='cpu',weights_only=True)
    if payload.get('format')!=FORMAT or payload.get('kind')!=kind or payload.get('identity')!=identity or payload.get('mapping')!=mapping['heads'][kind] or payload.get('policy')!=policy:
        raise ValueError('V2 checkpoint head/cache/mapping/policy/code identity mismatch')
    if payload.get('run_kind')!='train' and not (allow_smoke and payload.get('run_kind')=='smoke'):
        raise ValueError('V2 smoke checkpoint cannot be evaluated as a real trained head')
    model=IndependentHead(len(mapping['heads'][kind]['local_to_official']));model.load_state_dict(payload['model_state'],strict=True)
    return model.eval(),payload


def evaluate_head(model,val,kind,mapping,device,batch_size,smoke_limit=None):
    model.eval();n=min(len(val['features']),smoke_limit) if smoke_limit else len(val['features']);scores=[]
    with torch.inference_mode():
        for lo in range(0,n,batch_size):scores.append(model(val['features'][lo:min(lo+batch_size,n)].to(device)).cpu())
    targets=val['targets'][kind][:n]
    metrics=head_metrics(torch.cat(scores).numpy(),targets.numpy(),mapping['heads'][kind])
    if kind=='noun':
        metrics['oov_val_count']=int((targets<0).sum())
        metrics['oov_instances']=[dict(instance_id=r['instance_id'],official_noun_id=r['noun_id'],status='OOV_TRAIN_UNSEEN')
            for i,r in enumerate(val['rows'][:n]) if targets[i]<0]
    return metrics


def compact_metrics(metrics):
    return {k:{name:v[name] for name in ('accuracy','macro_f1','top5_accuracy','coverage')+(('oov_val_count',) if k=='noun' else ())}
        for k,v in metrics.items()}


def _fit_head(run,kind,policy,mapping,data,identity,device,smoke):
    # Reset before EACH branch: initialization, dropout and epoch ordering do not
    # depend on how long another head trained. No parameter or optimizer sharing.
    seed_everything(policy['seed'])
    model=IndependentHead(len(mapping['heads'][kind]['local_to_official'])).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=policy['learning_rate'],weight_decay=policy['weight_decay'])
    loader,pool=make_loader(data['train'],kind,mapping,policy,smoke=smoke)
    head_dir=run/kind;head_dir.mkdir();checkpoint=head_dir/('SMOKE_ONLY.pt' if smoke else 'best.pt')
    history=[];best=None;bad=0;updates=0
    for epoch in range(1,(1 if smoke else policy['max_epochs'])+1):
        model.train();total=0.;n=0
        for x,y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss=head_loss(model(x.to(device)),y.to(device),kind,mapping)
            if not torch.isfinite(loss):raise ValueError('Nonfinite V2 '+kind+' training loss')
            loss.backward();optimizer.step();updates+=1;total+=float(loss.detach())*len(x);n+=len(x)
            if smoke and updates>=policy['smoke']['optimizer_updates_per_head']:break
        validation=evaluate_head(model,data['val'],kind,mapping,device,policy['batch_size'],policy['smoke']['val_instances'] if smoke else None)
        score=validation['macro_f1']
        if smoke:improved,best,bad=True,score,0
        else:improved,best,bad=v1.checkpoint_selection(score,best,bad,policy['minimum_improvement'])
        if improved:save_checkpoint(checkpoint,model,kind,identity,mapping,policy,smoke,epoch,score)
        history.append(dict(epoch=epoch,optimizer_updates=updates,train_draws=n,loss=total/n,
            validation={k:validation[k] for k in ('accuracy','macro_f1','top5_accuracy','coverage')},
            best_checkpoint_updated=improved,non_improving_epochs=bad))
        cache_utils._atomic_json(head_dir/'history.json',history)
        print(json.dumps(dict(head=kind,epoch=epoch,loss=total/n,val_macro_f1=score,best=best)),flush=True)
        if not smoke and bad>=policy['early_stopping_patience']:break
    del optimizer,model;gc.collect()
    if device.type=='cuda':torch.cuda.empty_cache()
    saved,payload=load_checkpoint(checkpoint,kind,identity,mapping,policy,allow_smoke=smoke)
    metrics=evaluate_head(saved.to(device),data['val'],kind,mapping,device,policy['batch_size'],policy['smoke']['val_instances'] if smoke else None)
    del saved;gc.collect()
    if device.type=='cuda':torch.cuda.empty_cache()
    result=dict(status='COMPLETED',head=kind,checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),selected_epoch=payload['epoch'],
        validation_macro_f1=payload['validation_macro_f1'],epochs_executed=len(history),optimizer_updates=updates,train_pool=pool,metrics=metrics)
    cache_utils._atomic_json(head_dir/'RESULT.json',result)
    return result


def train_v2(smoke=False):
    policy,mapping,data,identity,baseline=load_v2_data()
    seed_everything(policy['seed']);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    run=new_run(smoke)
    cache_utils._atomic_json(run/'RUN.json',dict(format=FORMAT,run_kind='smoke' if smoke else 'train',identity=identity,
        policy=policy,status='RUNNING',video_encoder_executed=False))
    results={kind:_fit_head(run,kind,policy,mapping,data,identity,device,smoke) for kind in KINDS}
    metrics={k:v['metrics'] for k,v in results.items()}
    validate_baseline(baseline)
    comparison=None if smoke else compare_to_v1(metrics,baseline['metrics'])
    report=dict(format=FORMAT,status='COMPLETED',run_kind='smoke' if smoke else 'train',run_directory=str(run),
        device=str(device),identity=identity,heads=results,metrics=metrics,comparison=comparison,
        baseline_selected_epoch=baseline['selected_epoch'],no_leakage=identity['no_leakage'],video_encoder_executed=False,
        interpretation='bounded smoke only; not comparable to full V1' if smoke else 'independently selected heads on the same locked VAL subset and metrics as V1')
    cache_utils._atomic_json(run/'RESULT.json',report)
    if not smoke:
        cache_utils._atomic_json(OUTPUT_ROOT/'train/LATEST.json',dict(run_directory=str(run),result_sha256=sha(run/'RESULT.json'),
            heads={k:dict(checkpoint=v['checkpoint'],sha256=v['checkpoint_sha256']) for k,v in results.items()}))
    return report


def evaluate_v2(run_dir=None):
    policy,mapping,data,identity,baseline=load_v2_data()
    seed_everything(policy['seed'])
    pointer=None
    if run_dir is None:
        pointer=read(OUTPUT_ROOT/'train/LATEST.json');run=Path(pointer['run_directory']).resolve()
    else:run=Path(run_dir).resolve()
    if not run.is_relative_to((OUTPUT_ROOT/'train').resolve()):raise ValueError('V2 evaluation requires a real classifier_runs_v2/train run')
    completed=read(run/'RESULT.json')
    if completed.get('status')!='COMPLETED' or completed.get('run_kind')!='train' or completed.get('identity')!=identity:
        raise ValueError('V2 run is incomplete, smoke-only or incompatible')
    if pointer and pointer['result_sha256']!=sha(run/'RESULT.json'):raise ValueError('V2 latest result SHA mismatch')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');metrics={};epochs={}
    for kind in KINDS:
        path=run/kind/'best.pt';expected=completed['heads'][kind]['checkpoint_sha256']
        if sha(path)!=expected or (pointer and pointer['heads'][kind]['sha256']!=expected):raise ValueError('V2 '+kind+' checkpoint SHA differs')
        model,payload=load_checkpoint(path,kind,identity,mapping,policy)
        metrics[kind]=evaluate_head(model.to(device),data['val'],kind,mapping,device,policy['batch_size']);epochs[kind]=payload['epoch']
        del model;gc.collect()
        if device.type=='cuda':torch.cuda.empty_cache()
    validate_baseline(baseline)
    report=dict(format=FORMAT,status='COMPLETED',run_directory=str(run),selected_epochs=epochs,metrics=metrics,
        comparison=compare_to_v1(metrics,baseline['metrics']),identity=identity,baseline_checkpoint=baseline['checkpoint'],
        baseline_checkpoint_sha256=baseline['checkpoint_sha256'],baseline_selected_epoch=baseline['selected_epoch'],
        device=str(device),no_leakage=identity['no_leakage'],training=False,video_encoder_executed=False)
    destination=run/('EVALUATION_'+uuid.uuid4().hex[:8]+'.json');cache_utils._atomic_json(destination,report)
    report['report_path']=str(destination);return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',required=True,choices=('smoke-train-v2','train-heads-v2','evaluate-heads-v2'))
    parser.add_argument('--run-dir',type=Path,help='evaluate-heads-v2 only; defaults to latest complete real V2 run')
    args=parser.parse_args(argv)
    try:
        if args.run_dir is not None and args.stage!='evaluate-heads-v2':raise ValueError('--run-dir is evaluation-only; training always creates new V2 outputs')
        result=evaluate_v2(args.run_dir) if args.stage=='evaluate-heads-v2' else train_v2(smoke=args.stage=='smoke-train-v2')
        display={k:v for k,v in result.items() if k not in ('heads','metrics','comparison','identity')}
        display['metrics']=compact_metrics(result['metrics'])
        display['selected_epochs']=result.get('selected_epochs') or {k:v['selected_epoch'] for k,v in result['heads'].items()}
        display['comparison']=None if result['comparison'] is None else {k:{name:value for name,value in v.items() if name!='per_class_f1'} for k,v in result['comparison'].items()}
        print(json.dumps(display,indent=2,allow_nan=False));return 0
    except Exception as error:
        print(json.dumps(dict(status='FAILED',error_type=type(error).__name__,error=str(error))));return 1


if __name__=='__main__':raise SystemExit(main())
