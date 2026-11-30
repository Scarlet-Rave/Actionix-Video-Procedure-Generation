"""Manual VAL-only audit of frozen best heads; writes only hierarchy_audits JSON."""
import argparse
from contextlib import contextmanager
from datetime import datetime,timezone
import gc
import json
import os
from pathlib import Path
import uuid
import numpy as np
import torch
from integrity import ROOT,read,sha,digest
import feature_extraction as cache
import temporal_feature_full as temporal
import label_audit
import train_frozen_heads_v2 as v2
import train_temporal_heads_v3 as v3
from frozen_classifier import seed_everything,map_targets,IGNORE
from hierarchy_consistency import align_val_records,build_diagnostics

FORMAT='CORE_V3_HIERARCHY_CONSISTENCY_AUDIT_V1'
VERSION='1.0.0'
LOCK_FILE='HIERARCHY_AUDIT_LOCK.json'
OUTPUT_ROOT=ROOT/'hierarchy_audits'
MEAN_CACHE=ROOT/'feature_caches/videomae_full'
TEMPORAL_CACHE=ROOT/'feature_caches/videomae_temporal_full'
EXPECTED=dict(val_instances=3493,noun_in_vocab_instances=3419,noun_oov_instances=74,eligible_action_instances=2642)
SPECS=(('verb','v2','classifier_runs_v2'),('noun','v3','classifier_runs_v3_temporal'),('action','v3','classifier_runs_v3_temporal'))


def selected_checkpoint(kind,version,folder):
    """Resolve only recorded selection SHA/epoch, never newest file or filename."""
    base=(ROOT/folder/'train').resolve();pointer_path=base/'LATEST.json';pointer=read(pointer_path)
    run=Path(pointer['run_directory']).resolve()
    if not run.is_relative_to(base) or run==base or run.is_symlink():raise ValueError('Invalid selected train-run directory')
    result_path=run/'RESULT.json'
    if sha(result_path)!=pointer['result_sha256']:raise ValueError('Selected result SHA mismatch')
    result=read(result_path)
    if result.get('status')!='COMPLETED' or result.get('run_kind')!='train' or not result['identity']['no_leakage']:
        raise ValueError('Selected run incomplete, smoke-only or lacks no-leakage proof')
    expected_format=v2.FORMAT if version=='v2' else v3.FORMAT
    if result['format']!=expected_format:raise ValueError('Selected classifier version differs')
    head=result['heads'][kind];head_path=run/kind/'RESULT.json'
    if read(head_path)!=head:raise ValueError('Selected head/run result metadata disagree')
    # The V3 result records a selected hash, not a path: resolve that hash uniquely.
    candidates=[p for p in (run/kind).rglob('*.pt') if not p.is_symlink() and sha(p)==head['checkpoint_sha256']]
    if len(candidates)!=1:raise ValueError('Selected checkpoint cannot be uniquely verified: '+kind)
    path=candidates[0].resolve()
    if not path.is_relative_to(run/kind):raise ValueError('Selected checkpoint escapes its head directory')
    if version=='v2':
        recorded=pointer['heads'][kind]
        if Path(recorded['checkpoint']).resolve()!=path or recorded['sha256']!=head['checkpoint_sha256'] or Path(head['checkpoint']).resolve()!=path:
            raise ValueError('V2 checkpoint pointer/head/result disagree')
    payload=torch.load(path,map_location='cpu',weights_only=True)
    mapping=read(ROOT/'FROZEN_HEADS_CLASS_MAP.json')['heads'][kind]
    policy=read(ROOT/(v2.POLICY_FILE if version=='v2' else v3.POLICY_FILE))
    for name,value in dict(format=expected_format,kind=kind,run_kind='train',identity=result['identity'],mapping=mapping,policy=policy,epoch=head['selected_epoch']).items():
        if payload.get(name)!=value:raise ValueError('Selected checkpoint metadata mismatch: '+kind+'/'+name)
    history_path=run/kind/'history.json';history=read(history_path)
    if not history or len({r['epoch'] for r in history})!=len(history):raise ValueError('Ambiguous selected epoch history')
    def score(row):return row['validation']['macro_f1'] if version=='v2' else row['validation_macro_f1']
    if any(not isinstance(score(r),(int,float)) or not np.isfinite(score(r)) for r in history):raise ValueError('Nonfinite selection history')
    selected=min(history,key=lambda r:(-score(r),r['epoch']))
    if selected['epoch']!=payload['epoch'] or score(selected)!=payload['validation_macro_f1'] or payload['validation_macro_f1']!=head['metrics']['macro_f1']:
        raise ValueError('Checkpoint does not match independently selected best VAL macro-F1 epoch')
    return dict(kind=kind,version=version,checkpoint=str(path),checkpoint_sha256=sha(path),selected_epoch=payload['epoch'],
        validation_macro_f1=payload['validation_macro_f1'],identity=result['identity'],policy=policy,
        selected_metrics=head['metrics'],selection_files_sha256={str(p):sha(p) for p in (pointer_path,result_path,head_path,history_path,path)})


def validate_audit_lock(lock):
    if lock.get('format')!=FORMAT or lock.get('version')!=VERSION or lock.get('expected_inventory')!=EXPECTED:
        raise ValueError('Hierarchy audit identity/version/VAL counts differ')
    if digest({k:v for k,v in lock.items() if k!='lock_sha256'})!=lock['lock_sha256']:raise ValueError('Audit lock checksum differs')
    for name,expected in lock['source_files_sha256'].items():
        if sha(ROOT/name)!=expected:raise ValueError('Audit/Core source lock changed: '+name)
    for path,expected in lock['input_files_sha256'].items():
        if sha(path)!=expected:raise ValueError('Frozen audit input changed: '+path)
    for kind,version,folder in SPECS:
        if selected_checkpoint(kind,version,folder)!=lock['selected_heads'][kind]:
            raise ValueError('Selected best-head checkpoint/metadata changed: '+kind)
    return lock


def v3_files_snapshot():
    root=ROOT/'classifier_runs_v3_temporal';files={}
    if not root.is_dir() or root.is_symlink():raise ValueError('V3 outputs missing/unsafe')
    for path in sorted(root.rglob('*')):
        if path.is_symlink():raise ValueError('V3 protected symlink rejected')
        if path.is_file():files[path.relative_to(root).as_posix()]=[path.stat().st_size,sha(path)]
    return dict(files=files,sha256=digest(files))


@contextmanager
def protected_audit(lock):
    validate_audit_lock(lock)
    with v3.protected_session(read(ROOT/v3.LOCK_FILE)) as original:
        # This is the same snapshot used when V3 was trained: all old feature
        # cache bytes/V1/V2 results and code must still match, not just filenames.
        for kind in ('noun','action'):
            if original['sha256']!=lock['selected_heads'][kind]['identity']['protected_artifacts_sha256']:
                raise ValueError('Feature-cache/V1/V2 preservation identity differs from trained V3')
        before=v3_files_snapshot()
        proof=dict(v1_v2_and_feature_caches_sha256=original['sha256'],v3_runs_sha256=before['sha256'])
        try:yield proof
        finally:
            validate_audit_lock(lock)
            if v3_files_snapshot()!=before:raise ValueError('V3 protected checkpoints/results changed during audit')


def load_val_features(lock):
    context,mean_plan,all_rows,taxonomy,binding=label_audit.load_audit_context(MEAN_CACHE)
    integrity=label_audit.split_integrity(all_rows)
    mapping=read(ROOT/'FROZEN_HEADS_CLASS_MAP.json');v3.validate_mapping(all_rows,mapping)
    source_identity=lock['selected_heads']['verb']['identity']['verified_v1_cache_identity']
    if source_identity['feature_cache_identity']!=context['identity'] or source_identity['feature_plan_sha256']!=mean_plan['plan_sha256']:
        raise ValueError('Mean cache identity differs from selected V2 verb')
    state=cache.cache_inventory(MEAN_CACHE,all_rows)
    if state['observed_entry_counts']!=cache.FULL_COUNTS or state['unexpected_cache_entries'] or state['incomplete_transactions']:
        raise ValueError('Mean-cache missing/unexpected/incomplete entries')
    # Read TRAIN completion hashes for frozen full-inventory identity only.
    # No TRAIN tensor is loaded and no TRAIN predictions are made.
    proof=[]
    for row in all_rows:
        commit=read(MEAN_CACHE/row['split']/row['instance_id']/'COMPLETED.json')
        if commit['instance_id']!=row['instance_id'] or commit['format']!=mean_plan['format']:raise ValueError('Mean cache completion/source identity differs')
        proof.append([row['instance_id'],row['split'],commit['files_sha256']])
    if digest(proof)!=source_identity['verified_feature_inventory_sha256']:
        raise ValueError('Mean cache differs from V2 frozen inventory')
    plan=read(TEMPORAL_CACHE/'TEMPORAL_FULL_PLAN.json');manifest=read(TEMPORAL_CACHE/'TEMPORAL_FULL_MANIFEST.json')
    checksum=read(TEMPORAL_CACHE/'TEMPORAL_FULL_MANIFEST.sha256.json')
    if plan['baseline_identity']!=context['identity'] or plan['baseline_plan_sha256']!=mean_plan['plan_sha256'] or plan['instances']!=mean_plan['instances'] or plan['counts']!=cache.FULL_COUNTS:
        raise ValueError('Temporal/mean plan identity or ownership differs')
    if digest({k:v for k,v in plan.items() if k!='plan_sha256'})!=plan['plan_sha256']:raise ValueError('Temporal plan hash corrupt')
    if manifest['format']!=v3.CACHE_FORMAT or manifest['cache_version']!='1.0.0' or manifest['status']!='COMPLETE' or manifest['counts']!=cache.FULL_COUNTS or manifest['shape']!=[8,384] or manifest['dtype']!='float32' or manifest['total_instances']!=sum(cache.FULL_COUNTS.values()) or manifest['plan_sha256']!=plan['plan_sha256'] or manifest['baseline_identity']!=context['identity']:
        raise ValueError('Frozen temporal cache format/counts/shape differs')
    if digest({k:v for k,v in manifest.items() if k!='artifact_sha256'})!=manifest['artifact_sha256'] or checksum!=dict(file='TEMPORAL_FULL_MANIFEST.json',sha256=sha(TEMPORAL_CACHE/'TEMPORAL_FULL_MANIFEST.json'),artifact_sha256=manifest['artifact_sha256']):
        raise ValueError('Temporal manifest hash differs')
    for kind in ('noun','action'):
        identity=lock['selected_heads'][kind]['identity']
        if identity['temporal_artifact_sha256']!=manifest['artifact_sha256'] or identity['temporal_manifest_sha256']!=checksum['sha256'] or identity['class_map_sha256']!=sha(ROOT/'FROZEN_HEADS_CLASS_MAP.json'):
            raise ValueError('Temporal cache/map differs from selected V3 head')
    state=temporal.cache_inventory(TEMPORAL_CACHE,all_rows)
    if state['observed_entry_counts']!=cache.FULL_COUNTS or state['unexpected_cache_entries'] or state['incomplete_transactions']:
        raise ValueError('Temporal cache missing/unexpected/incomplete entries')
    records={}
    for item in manifest['instances']:
        key=item['instance_id']
        if key in records:raise ValueError('Duplicate temporal manifest instance ID')
        records[key]=item
    if [(r['instance_id'],r['split']) for r in manifest['instances']]!=[(r['instance_id'],r['split']) for r in all_rows]:
        raise ValueError('Temporal manifest/registered IDs or split order differ')
    selected=[r for r in all_rows if r['split']=='val'];mean_meta=[];temporal_meta=[];vectors=[];tokens=[]
    temporal_policy=temporal.load_policy()
    for row in selected:
        label_audit.validate_labels(row,taxonomy)
        base=MEAN_CACHE/'val'/row['instance_id'];destination=TEMPORAL_CACHE/'val'/row['instance_id']
        if base.is_symlink() or not base.resolve().is_relative_to(MEAN_CACHE.resolve()):raise ValueError('Mean cache entry escaped root')
        a=cache.verify_entry(base,row,mean_plan,context)
        temporal.verify_entry(TEMPORAL_CACHE,row,plan,context,mean_plan,temporal_policy)
        b=read(destination/'metadata.json')
        if temporal.artifact_record(TEMPORAL_CACHE,row)!=records[row['instance_id']]:raise ValueError('Temporal entry differs from frozen manifest')
        mean_meta.append(a);temporal_meta.append(b)
        vectors.append(np.load(base/'feature.npy',allow_pickle=False));tokens.append(np.load(destination/'feature.npy',allow_pickle=False))
    rows=align_val_records(mean_meta,temporal_meta)
    targets=map_targets(rows,mapping)
    counts=dict(val_instances=len(rows),noun_in_vocab_instances=int((targets['noun']!=IGNORE).sum()),noun_oov_instances=int((targets['noun']==IGNORE).sum()),eligible_action_instances=int((targets['action']!=IGNORE).sum()))
    if counts!=EXPECTED:raise ValueError('Expected3493VAL/3419noun/74OOV/2642actions; got '+str(counts))
    features=dict(verb=torch.from_numpy(np.stack(vectors)),temporal=torch.from_numpy(np.stack(tokens)))
    identity=dict(mean_cache_identity=context['identity'],mean_plan_sha256=mean_plan['plan_sha256'],mean_inventory_sha256=digest(proof),
        temporal_cache_identity=manifest['format'],temporal_cache_version=manifest['cache_version'],
        temporal_manifest_sha256=checksum['sha256'],temporal_artifact_sha256=manifest['artifact_sha256'],
        temporal_plan_sha256=plan['plan_sha256'],taxonomy=binding,counts=counts,no_leakage=integrity['no_leakage'])
    return features,rows,mapping,taxonomy,identity,mean_meta


def collect_scores(features,mapping,lock,device):
    output={};seed_everything(42)
    with v3.math_attention():
        for kind,version,_ in SPECS:
            selected=lock['selected_heads'][kind];module=v2 if version=='v2' else v3
            model,payload=module.load_checkpoint(Path(selected['checkpoint']),kind,selected['identity'],mapping,selected['policy'])
            if payload['epoch']!=selected['selected_epoch']:raise ValueError('Selected checkpoint epoch changed')
            model=model.to(device).eval();features_for_head=features['verb' if kind=='verb' else 'temporal'];scores=[]
            with torch.inference_mode():
                for lo in range(0,len(features_for_head),selected['policy']['batch_size']):
                    scores.append(model(features_for_head[lo:lo+selected['policy']['batch_size']].to(device)).cpu().numpy())
            output[kind]=np.concatenate(scores)
            del model;gc.collect()
            if device.type=='cuda':torch.cuda.empty_cache()
    return output


def verify_reproduced_metrics(metrics,lock):
    for kind in ('verb','noun','action'):
        previous=lock['selected_heads'][kind]['selected_metrics'];current=metrics[kind]
        for name in ('evaluated_instances','coverage','macro_f1_class_scope'):
            if current[name]!=previous[name]:raise ValueError('Reproduced head denominator/convention differs: '+kind+'/'+name)
        for name in ('accuracy','macro_f1','top5_accuracy'):
            if abs(current[name]-previous[name])>1e-12:raise ValueError('Selected checkpoint metrics did not reproduce: '+kind+'/'+name)


def prediction_records(rows,ranked,selected,matches,pairs,mapping,metadata):
    """JSON generator; logits/probabilities retain original class-map order."""
    for i,row in enumerate(rows):
        heads={}
        for kind in ('verb','noun','action'):
            r=ranked[kind]
            heads[kind]=dict(top1_official_id=int(r['top1_official'][i]),top5_official_ids=r['top5_official'][i].tolist(),
                logits=r['logits'][i].tolist(),probabilities=r['probabilities'][i].tolist())
        heads['action']['top5_taxonomy']=[dict(official_action_id=mapping['heads']['action']['local_to_official'][j],
            official_verb_id=int(pairs[j,0]),official_noun_id=int(pairs[j,1])) for j in ranked['action']['top5_local'][i]]
        yield dict(instance_id=row['instance_id'],recording_id=row['recording_id'],split='val',
            source_sha256=row['source']['source_sha256'],annotation_sha256=row['annotation_sha256'],
            provenance_sha256=digest(metadata[i]['extraction_provenance']),predictions=heads,
            hypothetical_reranked_action_id=mapping['heads']['action']['local_to_official'][selected[i]],
            joint_matching_top5_candidates=int(matches[i]),GT_used_for_routing=False,
            gt_diagnostics_only=dict(verb_id=row['verb_id'],noun_id=row['noun_id'],action_id=row['action_id'],
                noun_oov=row['noun_id'] not in mapping['heads']['noun']['local_to_official'],
                action_eligible=row['action_id'] in mapping['heads']['action']['local_to_official']))


def write_json(path,value):
    root=OUTPUT_ROOT.resolve();path=Path(path)
    if OUTPUT_ROOT.is_symlink() or not root.is_relative_to(ROOT.resolve()) or path.exists() or not path.resolve().is_relative_to(root) or path.parent.is_symlink():
        raise ValueError('Audit may write new files only inside hierarchy_audits')
    temp=path.with_name('.pending-'+uuid.uuid4().hex[:12])
    with temp.open('x',encoding='utf-8') as stream:
        json.dump(value,stream,separators=(',',':'),allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    os.rename(temp,path)


def write_audit(report,records,mapping):
    root=OUTPUT_ROOT.resolve()
    if OUTPUT_ROOT.is_symlink() or not root.is_relative_to(ROOT.resolve()):raise ValueError('Unsafe audit output directory')
    OUTPUT_ROOT.mkdir(exist_ok=True)
    run=OUTPUT_ROOT/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8]);run.mkdir()
    predictions=dict(format=FORMAT,version=VERSION,class_order={k:mapping['heads'][k]['local_to_official'] for k in ('verb','noun','action')},
        action_candidate_taxonomy=report['eligible_action_taxonomy'],
        instances=list(records))
    write_json(run/'PREDICTIONS.json',predictions);write_json(run/'REPORT.json',report)
    manifest=dict(format=FORMAT,version=VERSION,input_lock_sha256=sha(ROOT/LOCK_FILE),
        files_sha256={n:sha(run/n) for n in ('PREDICTIONS.json','REPORT.json')},selected_heads=report['selected_heads'],feature_cache_identities=report['feature_cache_identities'])
    manifest['artifact_sha256']=digest(manifest);write_json(run/'AUDIT_MANIFEST.json',manifest)
    return dict(report_directory=str(run),report_sha256=sha(run/'REPORT.json'),manifest_sha256=sha(run/'AUDIT_MANIFEST.json'))


def audit_best_heads():
    lock=read(ROOT/LOCK_FILE);start=datetime.now(timezone.utc)
    with protected_audit(lock) as proof:
        features,rows,mapping,taxonomy,identity,metadata=load_val_features(lock)
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        scores=collect_scores(features,mapping,lock,device)
        report,ranked,selected,matches,pairs=build_diagnostics(scores,rows,mapping,taxonomy)
        verify_reproduced_metrics(report['head_metrics'],lock)
        report.update(status='COMPLETED',format=FORMAT,version=VERSION,device=str(device),**identity['counts'],feature_cache_identities=identity,
            selected_heads={k:{n:v[n] for n in ('version','checkpoint','checkpoint_sha256','selected_epoch')} for k,v in lock['selected_heads'].items()},
            protected_artifacts=proof,no_leakage=identity['no_leakage'],training=False,video_encoder_executed=False,video_decoding=False,
            GT_used_for_routing=False,thresholds_tuned=False,production_predictions_modified=False,input_lock_sha256=sha(ROOT/LOCK_FILE),
            start_timestamp_utc=start.isoformat(),end_timestamp_utc=datetime.now(timezone.utc).isoformat())
        report['eligible_action_taxonomy']=[dict(official_action_id=official,official_verb_id=int(pair[0]),official_noun_id=int(pair[1]),
            action_label=taxonomy['actions'][official]['action']) for official,pair in zip(mapping['heads']['action']['local_to_official'],pairs)]
    # Write only after all preservation checks succeed. Never touch run/cache files.
    report['protected_artifacts'].update(feature_caches_byte_unchanged=True,v1_v2_byte_unchanged=True,v3_checkpoints_results_byte_unchanged=True)
    output=write_audit(report,prediction_records(rows,ranked,selected,matches,pairs,mapping,metadata),mapping)
    return report,output


def console_summary(report,output):
    return dict(**output,status='COMPLETED',format=FORMAT,version=VERSION,device=report['device'],val_instances=report['val_instances'],
        noun_in_vocab_instances=report['noun_in_vocab_instances'],noun_oov_instances=report['noun_oov_instances'],eligible_action_instances=report['eligible_action_instances'],
        structural_consistency=report['structural_consistency'],rescue_opportunities=report['rescue_opportunities'],
        rerank={k:v for k,v in report['rerank'].items() if k not in ('original','reranked')},
        original_action_metrics={k:report['head_metrics']['action'][k] for k in ('accuracy','macro_f1','top5_accuracy')},
        reranked_action_metrics={k:report['rerank']['reranked'][k] for k in ('accuracy','macro_f1')},
        largest_positive_f1_changes=report['largest_positive_f1_changes'],largest_negative_f1_changes=report['largest_negative_f1_changes'],
        inconsistent_verb_action_pairs=report['inconsistent_verb_action_pairs'][:10],inconsistent_noun_action_pairs=report['inconsistent_noun_action_pairs'][:10],
        no_leakage=report['no_leakage'],training=False,video_encoder_executed=False,video_decoding=False,GT_used_for_routing=False,thresholds_tuned=False)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',required=True,choices=('audit-best-heads',));parser.parse_args(argv)
    try:
        report,output=audit_best_heads();print(json.dumps(console_summary(report,output),indent=2,allow_nan=False));return 0
    except Exception as error:
        print(json.dumps(dict(status='FAILED',error_type=type(error).__name__,error=str(error),training=False,video_encoder_executed=False,video_decoding=False)));return 1


if __name__=='__main__':raise SystemExit(main())
