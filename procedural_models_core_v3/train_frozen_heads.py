"""Manual frozen-feature multi-task training/evaluation. Never execute VideoMAE."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import uuid
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from integrity import ROOT, read, sha, digest
import feature_extraction as features
import label_audit
from frozen_classifier import (FrozenFeatureClassifier,build_class_map,map_targets,masked_multitask_loss,
    evaluation_metrics,seed_everything)

POLICY_FILE='FROZEN_HEADS_POLICY.json'
MAP_FILE='FROZEN_HEADS_CLASS_MAP.json'
FORMAT='CORE_V3_FROZEN_COMPACT_HEADS_V1'
OUTPUT_ROOT=ROOT/'classifier_runs'


def load_policy_and_map():
    policy=read(ROOT/POLICY_FILE);mapping=read(ROOT/MAP_FILE)
    if policy['active'] or policy['head_sizes']!={'verb':24,'noun':74,'action':320}:
        raise ValueError('Compact classifier must remain inactive with frozen 24/74/320 heads')
    if policy['seed']!=42 or policy['optimizer']!='AdamW' or policy['learning_rate']!=1e-3 or policy['max_epochs']!=30 or policy['early_stopping_patience']!=5:
        raise ValueError('Frozen training policy differs')
    if {k:len(v['local_to_official']) for k,v in mapping['heads'].items()}!=policy['head_sizes']:
        raise ValueError('Discovered class counts differ from frozen 24/74/320 policy')
    return policy,mapping


def load_cached_data(smoke=False):
    """Preload at most18MiB of full features; smoke verifies/loads only16+8 vectors.

    Entire inventory/registered ownership and producer bindings are always checked.
    No source-media or pretrained-model loader is called.
    """
    policy,mapping=load_policy_and_map();cache=features.DEFAULT_FULL_OUTPUT
    with features.resumable_run(cache,read_only=True):
        context,plan,rows,taxonomy,binding=label_audit.load_audit_context(cache)
        integrity=label_audit.split_integrity(rows)
        if build_class_map(rows,taxonomy)!=mapping:raise ValueError('Frozen map/weights differ from TRAIN-only derivation')
        inventory=features.cache_inventory(cache,rows)
        if inventory['unexpected_cache_entries'] or inventory['observed_entry_counts']!=features.FULL_COUNTS:
            raise ValueError('Full cache must contain exactly8417TRAIN and3493VAL matching entries')
        selected=([r for s in ('train','val') for r in [v for v in rows if v['split']==s][:policy['smoke'][s+'_instances']]] if smoke else rows)
        arrays={s:[] for s in ('train','val')};selected_rows={s:[] for s in arrays};inventory_proof=[]
        for row in selected:
            entry=cache/row['split']/row['instance_id']
            try:
                meta=features.verify_entry(entry,row,plan,context)
                label_audit.validate_labels(meta['instance'],taxonomy)
                vector=np.load(entry/'feature.npy',allow_pickle=False)
            except Exception as error:
                raise ValueError(f'Cached instance {row["split"]}/{row["instance_id"]} failed: {error}') from error
            arrays[row['split']].append(vector);selected_rows[row['split']].append(row)
            commit=read(entry/'COMPLETED.json')
            inventory_proof.append([row['instance_id'],row['split'],commit['files_sha256']])
        data={s:dict(features=torch.from_numpy(np.stack(arrays[s]).astype(np.float32,copy=False)),
            targets=map_targets(selected_rows[s],mapping),rows=selected_rows[s]) for s in arrays}
    identity=dict(format=FORMAT,feature_cache_identity=context['identity'],feature_plan_sha256=plan['plan_sha256'],
        verified_feature_inventory_sha256=digest(inventory_proof),verified_feature_counts={s:len(selected_rows[s]) for s in selected_rows},
        verification_scope='bounded smoke 16TRAIN/8VAL vectors plus complete inventory/ownership' if smoke else 'all11910cache entries',
        class_map_sha256=sha(ROOT/MAP_FILE),policy_sha256=sha(ROOT/POLICY_FILE),
        classifier_code_sha256={name:sha(ROOT/name) for name in ('frozen_classifier.py','train_frozen_heads.py')},
        taxonomy_sha256=binding['actions_csv_sha256'],no_leakage=integrity['no_leakage'])
    return policy,mapping,data,identity


def _atomic_checkpoint(path,payload):
    temp=path.with_name('.checkpoint-'+uuid.uuid4().hex[:10])
    with temp.open('wb') as stream:
        torch.save(payload,stream);stream.flush();os.fsync(stream.fileno())
    os.replace(temp,path)


def save_checkpoint(path,model,identity,mapping,policy,run_kind,epoch,score):
    _atomic_checkpoint(path,dict(format=FORMAT,run_kind=run_kind,epoch=epoch,validation_composite=score,
        identity=identity,class_map=mapping,policy=policy,
        model_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}))


def load_checkpoint(path,identity,mapping,policy,allow_smoke=False):
    value=torch.load(path,map_location='cpu',weights_only=True)
    if value.get('format')!=FORMAT or value.get('identity')!=identity or value.get('class_map')!=mapping or value.get('policy')!=policy:
        raise ValueError('Checkpoint feature/map/policy/code identity differs; no compatibility override')
    if value.get('run_kind')!='train' and not (allow_smoke and value.get('run_kind')=='smoke'):
        raise ValueError('Smoke checkpoints cannot be used as real trained classifiers')
    model=FrozenFeatureClassifier(mapping);model.load_state_dict(value['model_state'],strict=True)
    return model.eval(),value


def evaluate_model(model,split_data,mapping,device,batch_size):
    model.eval();outputs={k:[] for k in mapping['heads']}
    with torch.inference_mode():
        for start in range(0,len(split_data['features']),batch_size):
            scores=model(split_data['features'][start:start+batch_size].to(device))
            for k,v in scores.items():outputs[k].append(v.cpu())
    report=evaluation_metrics({k:torch.cat(v) for k,v in outputs.items()},split_data['targets'],mapping)
    rows=split_data['rows'];targets=split_data['targets']
    report['eligibility_diagnostics']=dict(
        noun_oov_instances=[dict(instance_id=r['instance_id'],official_noun_id=r['noun_id'],status='OOV_TRAIN_UNSEEN')
            for i,r in enumerate(rows) if targets['noun'][i]<0],
        action_ineligible_instances=[dict(instance_id=r['instance_id'],official_action_id=r['action_id'],status='OUTSIDE_ELIGIBLE_ACTION_HEAD')
            for i,r in enumerate(rows) if targets['action'][i]<0],
        definition='Ground-truth eligibility diagnostics only; no remapping or GT-driven inference routing')
    return report


def metric_summary(report):
    return dict(macro_f1_composite=report['macro_f1_composite'],
        heads={k:{name:report[k][name] for name in ('accuracy','macro_f1','evaluated_instances','coverage','top5_accuracy')+ (('oov_val_count',) if k=='noun' else ())}
            for k in ('verb','noun','action')},hierarchical_fallback=report['hierarchical_fallback'])


def checkpoint_selection(score,best,bad_epochs,minimum_improvement=0.0):
    if score is None or not np.isfinite(score):raise ValueError('Validation composite must be finite')
    improved=best is None or score>best+minimum_improvement
    return improved,score if improved else best,0 if improved else bad_epochs+1


def new_run(kind):
    parent=OUTPUT_ROOT/kind;parent.mkdir(parents=True,exist_ok=True)
    path=parent/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8])
    path.mkdir();return path


def training_loader(split_data,batch_size,seed):
    if any(r['split']!='train' for r in split_data['rows']):raise ValueError('VAL/test rows cannot enter an optimization loader')
    targets=split_data['targets']
    dataset=TensorDataset(split_data['features'],*[targets[k] for k in ('verb','noun','action')])
    generator=torch.Generator().manual_seed(seed)
    return DataLoader(dataset,batch_size=batch_size,shuffle=True,generator=generator,num_workers=0,drop_last=False)


def train(smoke=False):
    policy,mapping,data,identity=load_cached_data(smoke=smoke)
    seed_everything(policy['seed']);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=FrozenFeatureClassifier(mapping).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=policy['learning_rate'],weight_decay=policy['weight_decay'])
    weights={k:torch.tensor(v['class_weights'],dtype=torch.float32,device=device) for k,v in mapping['heads'].items()}
    batch_size=policy['smoke']['batch_size'] if smoke else policy['batch_size']
    loader=training_loader(data['train'],batch_size,policy['seed'])
    kind='smoke' if smoke else 'train';run=new_run(kind);history=[];best=None;bad_epochs=0;updates=0
    checkpoint=run/('SMOKE_ONLY.pt' if smoke else 'best.pt')
    features._atomic_json(run/'RUN.json',dict(status='RUNNING',run_kind=kind,identity=identity,policy=policy,
        training_counts={s:len(v['features']) for s,v in data.items()},video_encoder_executed=False))
    for epoch in range(1,(1 if smoke else policy['max_epochs'])+1):
        model.train();totals={'loss':0.0,'verb':0.0,'noun':0.0,'action':0.0};n=0;action_valid=0
        for x,verb,noun,action in loader:
            targets={k:t.to(device) for k,t in zip(('verb','noun','action'),(verb,noun,action))}
            optimizer.zero_grad(set_to_none=True)
            loss,terms=masked_multitask_loss(model(x.to(device)),targets,weights)
            if not torch.isfinite(loss):raise ValueError('Nonfinite training loss; stopping without retry')
            loss.backward();optimizer.step();updates+=1
            n+=len(x);action_valid+=int((action>=0).sum());totals['loss']+=float(loss.detach())*len(x)
            for k,value in terms.items():totals[k]+=float(value.detach())*len(x)
            if smoke and updates>=policy['smoke']['optimizer_updates']:break
        validation=evaluate_model(model,data['val'],mapping,device,policy['batch_size'])
        score=validation['macro_f1_composite']
        if not smoke and score is None:raise ValueError('Validation composite undefined; no checkpoint selection permitted')
        if smoke:improved,best,bad_epochs=True,score,0
        else:improved,best,bad_epochs=checkpoint_selection(score,best,bad_epochs,policy['minimum_improvement'])
        if improved:
            save_checkpoint(checkpoint,model,identity,mapping,policy,kind,epoch,score)
            if not smoke:
                features._atomic_json(OUTPUT_ROOT/'train/LATEST.json',dict(checkpoint=str(checkpoint),sha256=sha(checkpoint),
                    run_directory=str(run),epoch=epoch,validation_composite=score))
        entry=dict(epoch=epoch,optimizer_updates=updates,train_instances_used=n,eligible_action_instances_used=action_valid,
            action_masked_instances_used=n-action_valid,loss={k:v/n for k,v in totals.items()},
            validation=metric_summary(validation),best_checkpoint_updated=improved,non_improving_epochs=bad_epochs)
        history.append(entry);features._atomic_json(run/'history.json',history)
        print(json.dumps(dict(epoch=epoch,loss=entry['loss']['loss'],validation_composite=score,best=best)),flush=True)
        if not smoke and bad_epochs>=policy['early_stopping_patience']:break
    # Prove the saved file reloads; never overwrite another run or promote smoke.
    saved,payload=load_checkpoint(checkpoint,identity,mapping,policy,allow_smoke=smoke)
    final=evaluate_model(saved.to(device),data['val'],mapping,device,policy['batch_size'])
    result=dict(status='COMPLETED',run_kind=kind,run_directory=str(run),checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),
        selected_epoch=payload['epoch'],epochs_executed=len(history),optimizer_updates=updates,device=str(device),
        evaluation=final,no_leakage=identity['no_leakage'],video_encoder_executed=False,
        interpretation='bounded smoke, not real training results' if smoke else 'frozen-feature classifier; no encoder training')
    features._atomic_json(run/'RESULT.json',result)
    return result


def evaluate_heads(checkpoint=None):
    policy,mapping,data,identity=load_cached_data(smoke=False)
    if checkpoint is None:
        pointer=read(OUTPUT_ROOT/'train/LATEST.json');checkpoint=Path(pointer['checkpoint'])
        if sha(checkpoint)!=pointer['sha256']:raise ValueError('Latest best-checkpoint SHA differs')
    else:checkpoint=Path(checkpoint).resolve()
    if not checkpoint.is_relative_to((OUTPUT_ROOT/'train').resolve()):raise ValueError('Evaluation requires a real classifier train-run checkpoint')
    model,payload=load_checkpoint(checkpoint,identity,mapping,policy)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    metrics=evaluate_model(model.to(device),data['val'],mapping,device,policy['batch_size'])
    report=dict(status='COMPLETED',checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),selected_epoch=payload['epoch'],
        device=str(device),val_instances=len(data['val']['features']),metrics=metrics,identity=identity,
        no_leakage=identity['no_leakage'],video_encoder_executed=False,training=False)
    destination=checkpoint.parent/('EVALUATION_'+uuid.uuid4().hex[:8]+'.json')
    features._atomic_json(destination,report);report['report_path']=str(destination)
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',required=True,choices=('smoke-train','train-heads','evaluate-heads'))
    parser.add_argument('--checkpoint',type=Path,help='evaluate-heads only; default latest real best checkpoint')
    args=parser.parse_args(argv)
    try:
        if args.checkpoint is not None and args.stage!='evaluate-heads':raise ValueError('--checkpoint is evaluation-only; no continuation beyond the frozen schedule')
        result=evaluate_heads(args.checkpoint) if args.stage=='evaluate-heads' else train(smoke=args.stage=='smoke-train')
        display={k:v for k,v in result.items() if k not in ('metrics','evaluation')}
        for name in ('metrics','evaluation'):
            if name in result:display[name]=metric_summary(result[name])
        print(json.dumps(display,indent=2,allow_nan=False));return 0
    except Exception as error:
        print(json.dumps(dict(status='FAILED',error_type=type(error).__name__,error=str(error))));return 1


if __name__=='__main__':raise SystemExit(main())
