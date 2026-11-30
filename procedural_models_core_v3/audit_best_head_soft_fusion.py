"""Manual VAL-only V2/V4/V3 fixed fusion audit. Never train or run an encoder."""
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
import audit_hierarchy_consistency as hierarchy
import train_frozen_heads_v2 as v2
import train_temporal_heads_v3 as v3
import train_spatiotemporal_heads_v4 as v4
from frozen_classifier import seed_everything,head_metrics,map_targets
from hierarchy_consistency import align_val_records
from soft_probability_fusion import EPS,WEIGHTS,candidate_mapping
from best_head_soft_fusion import align_saved_records,select_fusions,verify_previous_fusion,verify_metrics,build_report

FORMAT='CORE_BEST_HEAD_SOFT_FUSION_AUDIT_V2'
VERSION='2.0.0'
LOCK_FILE='BEST_HEAD_SOFT_FUSION_AUDIT_V2_LOCK.json'
OUTPUT_ROOT=ROOT/'best_head_soft_fusion_audits'
EXPECTED=dict(val_instances=3493,noun_in_vocab_instances=3419,noun_oov_instances=74,eligible_action_instances=2642)
PREVIOUS_BASELINE=dict(accuracy=.18054504163512491,macro_f1=.03250789529578775,top5_accuracy=.4057532172596518,evaluated_instances=2642)
SPECS={
    'verb':('v2','classifier_runs_v2/train/20261027T173018Z_cc468b04/verb/best.pt',19,'02b41dacf44bbd81f3b3b5501c17fcd877c847c6bb80bc864c36008f8c376c06'),
    'noun':('v4','classifier_runs_v4_spatiotemporal/train/20261029T104146Z_8269f3b0/noun/best.pt',16,'c87e2657eef5595736c76c9f6c9ab7c0110adaf87d8cc273059c3a83ca2929c4'),
    'action':('v3','classifier_runs_v3_temporal/train/20261028T063438Z_24d64e8f/action/best.pt',12,'df9d8f3b410a82ad0601d85bbd3378b350af96376b12590cef8fa979b9bcaff8'),
}


def validate_selected(selected):
    if set(selected)!=set(SPECS):raise ValueError('Exactly V2 verb, V4 noun, V3 action are required')
    for kind,(version,relative,epoch,expected_sha) in SPECS.items():
        item=selected[kind];path=Path(item['checkpoint'])
        if item['kind']!=kind or item['version']!=version or item['selected_epoch']!=epoch or item['checkpoint_sha256']!=expected_sha or path.resolve()!=(ROOT/relative).resolve():
            raise ValueError('Exact frozen checkpoint identity differs: '+kind)
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT.resolve()) or sha(path)!=expected_sha:raise ValueError('Selected checkpoint SHA mismatch: '+kind)
        run=path.parent.parent;result=read(run/'RESULT.json');head=read(path.parent/'RESULT.json')
        if result.get('status')!='COMPLETED' or result.get('run_kind')!='train' or not result['identity']['no_leakage'] or result['heads'][kind]!=head:
            raise ValueError('Selected real run/head completion proof differs: '+kind)
        if result['identity']!=item['identity'] or head['checkpoint_sha256']!=expected_sha or head['selected_epoch']!=epoch or head['metrics']!=item['selected_metrics']:
            raise ValueError('Selected run/head metadata identity differs: '+kind)
        history=read(path.parent/'history.json')
        if not history or len({r['epoch'] for r in history})!=len(history):raise ValueError('Ambiguous checkpoint selection history')
        def score(row):return row['validation_macro_f1'] if version=='v3' else row['validation']['macro_f1']
        if any(not isinstance(score(r),(int,float)) or not np.isfinite(score(r)) for r in history):raise ValueError('Invalid recorded macro-F1 history')
        best=min(history,key=lambda r:(-score(r),r['epoch']))
        if best['epoch']!=epoch or score(best)!=item['validation_macro_f1'] or score(best)!=head['metrics']['macro_f1']:
            raise ValueError('Checkpoint is not the independently selected epoch: '+kind)


def validate_lock(lock):
    if lock.get('format')!=FORMAT or lock.get('version')!=VERSION or lock.get('eps')!=EPS or lock.get('weights')!=WEIGHTS or lock.get('expected_inventory')!=EXPECTED:
        raise ValueError('Best-head fusion fixed identity/policy/inventory differs')
    if digest({k:v for k,v in lock.items() if k!='lock_sha256'})!=lock.get('lock_sha256'):raise ValueError('Best-head fusion lock SHA differs')
    if lock.get('scoreability')!=dict(eligible_action_classes=320,scoreable_action_classes=320,unscoreable_action_classes=0,noun_absent_action_classes=0):raise ValueError('Exactly320 eligible scoreable candidates are required')
    for name,expected in lock['source_files_sha256'].items():
        path=(ROOT/name).resolve()
        if not path.is_relative_to(ROOT.resolve()) or sha(path)!=expected:raise ValueError('Protected source changed: '+name)
    for name,expected in lock['input_files_sha256'].items():
        path=(ROOT/name).resolve()
        if not path.is_relative_to(ROOT.resolve()) or sha(path)!=expected:raise ValueError('Frozen audit input changed: '+name)
    validate_selected(lock['selected_heads'])
    previous=read(ROOT/lock['previous_soft_fusion_report'])
    for key,expected in PREVIOUS_BASELINE.items():
        if previous['fused_action_metrics'][key]!=expected:raise ValueError('Previous frozen fusion baseline differs: '+key)
    if previous['eps']!=EPS or previous['weights']!=WEIGHTS or previous['GT_used_for_routing'] or previous['weights_tuned'] or previous['thresholds_tuned'] or previous['temperature_scaling']:
        raise ValueError('Previous fusion formula/policy differs')
    return lock


def v4_snapshot():
    root=ROOT/'classifier_runs_v4_spatiotemporal';files={}
    if root.is_symlink() or not root.is_dir():raise ValueError('V4 protected runs missing/unsafe')
    for path in sorted(root.rglob('*')):
        if path.is_symlink():raise ValueError('V4 protected symlink rejected')
        if path.is_file():files[path.relative_to(root).as_posix()]=[path.stat().st_size,sha(path)]
    return digest(files)


@contextmanager
def protected_audit(lock):
    validate_lock(lock)
    # V4 uses individual cache contracts, including the original writer-less
    # pilot. Do not invoke old whole-parent-tree hierarchy/soft-audit guards.
    with v4.protected_session(read(ROOT/v4.LOCK_FILE)) as old:
        before=v4_snapshot()
        try:yield dict(v1_v2_v3_caches_audits_active_pipeline_sha256=old['sha256'],v4_runs_sha256=before)
        finally:
            validate_lock(lock)
            if v4_snapshot()!=before:raise ValueError('V4 checkpoints/results changed during best-head fusion audit')


def load_val_features(lock):
    # Unchanged loader verifies original/temporal plans and loads only VAL
    # tensors. The old Noun V3 spec remains its historical temporal reference.
    hlock=read(ROOT/'HIERARCHY_AUDIT_LOCK.json')
    features,rows,mapping,taxonomy,identity,metadata=hierarchy.load_val_features(hlock)
    all_rows=read(ROOT/'LOCAL_DATA_MANIFEST.json')['fine_instances']
    manifest=read(v4.CACHE/'MANIFEST.json');plan=read(v4.CACHE/'PLAN.json')
    v4.validate_manifest(manifest,read(v4.CACHE/'MANIFEST.sha256.json'),plan,all_rows,read(ROOT/v4.LOCK_FILE))
    v4.cache_inventory(all_rows)
    noun_identity=lock['selected_heads']['noun']['identity']
    if (noun_identity['cache_artifact_sha256']!=manifest['artifact_sha256'] or noun_identity['cache_manifest_sha256']!=sha(v4.CACHE/'MANIFEST.json')
            or noun_identity['cache_plan_sha256']!=plan['plan_sha256'] or noun_identity['class_policy_identity']!=sha(ROOT/'FROZEN_HEADS_CLASS_MAP.json')):
        raise ValueError('V4 noun cache/map differs from trained identity')
    if plan['baseline_identity']!=identity['mean_cache_identity'] or plan['original_plan_sha256']!=identity['mean_plan_sha256'] or plan['temporal_full_manifest_sha256']!=identity['temporal_manifest_sha256']:
        raise ValueError('Spatial/original/temporal frozen source identities disagree')
    records={r['instance_id']:r for r in manifest['instances']}
    spatial=np.empty((len(rows),8,2,2,384),np.float32);spatial_metadata=[]
    for i,row in enumerate(rows):
        spatial[i]=v4.load_entry(row,records[row['instance_id']],plan,manifest)
        spatial_metadata.append(read(v4.CACHE/'val'/row['instance_id']/'metadata.json'))
    if align_val_records(metadata,spatial_metadata)!=rows:raise ValueError('V2/V4/V3 canonical prediction ownership differs')
    features=dict(verb=features['verb'],noun=torch.from_numpy(spatial),action=features['temporal'])
    if identity['counts']!=EXPECTED or any(len(x)!=EXPECTED['val_instances'] for x in features.values()):raise ValueError('Expected VAL/OOV/action counts differ')
    identity.update(spatial_cache_identity=v4.CACHE_FORMAT,spatial_manifest_sha256=sha(v4.CACHE/'MANIFEST.json'),spatial_artifact_sha256=manifest['artifact_sha256'],spatial_plan_sha256=plan['plan_sha256'],
        feature_shapes=dict(verb=[384],noun=[8,2,2,384],action=[8,384]))
    return features,rows,mapping,taxonomy,identity,metadata


def collect_scores(features,mapping,lock,device):
    output={};seed_everything(42)
    expected_shapes=dict(verb=(384,),noun=(8,2,2,384),action=(8,384))
    if set(features)!=set(SPECS):raise ValueError('Exactly the three selected feature representations are required')
    for kind,x in features.items():
        if x.dtype!=torch.float32 or tuple(x.shape[1:])!=expected_shapes[kind] or not torch.isfinite(x).all():raise ValueError('Wrong finite feature shape/dtype for '+kind)
    with v3.math_attention():
        for kind in ('verb','noun','action'):
            selected=lock['selected_heads'][kind];module={'verb':v2,'noun':v4,'action':v3}[kind];model=None
            try:
                model,payload=module.load_checkpoint(Path(selected['checkpoint']),kind,selected['identity'],mapping,selected['policy'])
                if payload['epoch']!=selected['selected_epoch']:raise ValueError('Exact selected epoch changed: '+kind)
                model=model.to(device).eval();scores=[];x=features[kind];batch=selected['policy']['batch_size']
                with torch.inference_mode():
                    for lo in range(0,len(x),batch):scores.append(model(x[lo:lo+batch].to(device)).cpu().numpy())
                output[kind]=np.concatenate(scores)
            finally:
                del model;gc.collect()
                if device.type=='cuda':torch.cuda.empty_cache()
    return output


def previous_predictions(lock,rows,metadata,mapping,current_logits):
    saved=read(ROOT/lock['previous_hierarchy_predictions'])
    if saved['class_order']!={k:mapping['heads'][k]['local_to_official'] for k in ('verb','noun','action')}:raise ValueError('Previous probability class order differs')
    aligned=align_saved_records(rows,metadata,saved['instances'])
    historical={k:np.asarray([r['predictions'][k]['logits'] for r in aligned],dtype=np.float64) for k in ('verb','noun','action')}
    # The intervention is the noun head only. Shared-head output must reproduce.
    for kind in ('verb','action'):
        if historical[kind].shape!=current_logits[kind].shape or not np.allclose(historical[kind],current_logits[kind],rtol=0,atol=1e-6):
            raise ValueError('Shared '+kind+' logits did not reproduce the frozen baseline')
    previous=read(ROOT/lock['previous_soft_fusion_report'])
    records=align_saved_records(rows,metadata,previous['instance_diagnostics'],annotation_required=False)
    return historical['noun'],previous,records


def prediction_records(rows,metadata,selection,targets,mapping):
    ids=selection['candidates']['action_official_ids'];ranked=selection['ranked']
    for i,row in enumerate(rows):
        yield dict(instance_id=row['instance_id'],split='val',recording_id=row['recording_id'],source_sha256=row['source']['source_sha256'],
            annotation_sha256=row['annotation_sha256'],provenance_sha256=digest(metadata[i]['extraction_provenance']),GT_used_for_routing=False,
            heads={k:dict(logits=r['logits'][i].tolist(),probabilities=r['probabilities'][i].tolist()) for k,r in ranked.items()},
            raw_action_v3_top1=int(ids[ranked['action']['top5_local'][i,0]]),
            previous_fusion=dict(top1=int(ids[selection['previous']['top1_local'][i]]),top5=ids[selection['previous']['top5_local'][i]].tolist(),scores=selection['previous']['scores'][i].tolist()),
            new_fusion=dict(top1=int(ids[selection['current']['top1_local'][i]]),top5=ids[selection['current']['top5_local'][i]].tolist(),scores=selection['current']['scores'][i].tolist()),
            gt_diagnostics_only=dict(official_action_id=row['action_id'],action_eligible=bool(targets['action'][i]>=0),noun_oov=bool(targets['noun'][i]<0)))


def write_json(path,value):
    path=Path(path);root=OUTPUT_ROOT.resolve()
    if OUTPUT_ROOT.is_symlink() or not root.is_relative_to(ROOT.resolve()) or path.exists() or not path.resolve().is_relative_to(root) or path.parent.is_symlink():raise ValueError('Write only new files inside best_head_soft_fusion_audits')
    if path.name not in ('REPORT.json','PREDICTIONS.json','AUDIT_MANIFEST.json'):raise ValueError('Unexpected audit output filename')
    temporary=path.with_name('.pending-'+uuid.uuid4().hex[:12])
    with temporary.open('x',encoding='utf-8') as stream:
        json.dump(value,stream,separators=(',',':'),allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    os.rename(temporary,path)


def write_audit(report,records,mapping):
    if OUTPUT_ROOT.is_symlink() or not OUTPUT_ROOT.resolve().is_relative_to(ROOT.resolve()):raise ValueError('Unsafe best-head audit output directory')
    OUTPUT_ROOT.mkdir(exist_ok=True);run=OUTPUT_ROOT/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8]);run.mkdir()
    write_json(run/'REPORT.json',report)
    write_json(run/'PREDICTIONS.json',dict(format=FORMAT,version=VERSION,action_class_order=mapping['heads']['action']['local_to_official'],instances=list(records)))
    manifest=dict(format=FORMAT,version=VERSION,status='COMPLETE',input_lock_sha256=sha(ROOT/LOCK_FILE),
        files_sha256={n:sha(run/n) for n in ('REPORT.json','PREDICTIONS.json')},selected_heads=report['selected_heads'],feature_cache_identities=report['feature_cache_identities'])
    manifest['artifact_sha256']=digest(manifest);write_json(run/'AUDIT_MANIFEST.json',manifest)
    return dict(report_directory=str(run),report_sha256=manifest['files_sha256']['REPORT.json'],manifest_sha256=sha(run/'AUDIT_MANIFEST.json'))


def audit_best_head_soft_fusion():
    lock=read(ROOT/LOCK_FILE);start=datetime.now(timezone.utc)
    with protected_audit(lock) as proof:
        features,rows,mapping,taxonomy,identity,metadata=load_val_features(lock)
        candidates=candidate_mapping(mapping,taxonomy)
        if {k:candidates[k] for k in lock['scoreability']}!=lock['scoreability'] or digest(candidates['pairs'].tolist())!=lock['candidate_taxonomy_sha256']:
            raise ValueError('Locked full320 action scoreability/taxonomy differs')
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');logits=collect_scores(features,mapping,lock,device)
        old_noun,previous,old_records=previous_predictions(lock,rows,metadata,mapping,logits)
        selection=select_fusions(logits['verb'],old_noun,logits['noun'],logits['action'],mapping,taxonomy)
        verify_previous_fusion(selection,old_records,previous,mapping)
        report,targets=build_report(selection,rows,mapping,previous)
        for kind in ('verb','noun','action'):
            metrics=head_metrics(logits[kind],targets[kind],mapping['heads'][kind])
            verify_metrics(metrics,lock['selected_heads'][kind]['selected_metrics'],kind+' selected head')
        if report['counts']!=EXPECTED:raise ValueError('Computed metric inventory differs')
        report.update(format=FORMAT,version=VERSION,status='COMPLETED',device=str(device),feature_cache_identities=identity,
            selected_heads={k:{n:v[n] for n in ('version','checkpoint','checkpoint_sha256','selected_epoch')} for k,v in lock['selected_heads'].items()},
            previous_soft_fusion_report=lock['previous_soft_fusion_report'],input_lock_sha256=sha(ROOT/LOCK_FILE),protected_artifacts=proof,
            files_written_only_to_audit_directory=True,no_leakage=identity['no_leakage'],training=False,video_encoder_executed=False,video_decoding=False,
            GT_used_for_routing=False,weights_tuned=False,thresholds_tuned=False,temperature_scaling=False,calibration_fitting=False,production_predictions_modified=False,
            start_timestamp_utc=start.isoformat(),end_timestamp_utc=datetime.now(timezone.utc).isoformat())
    report['protected_artifacts']['all_previous_artifacts_byte_unchanged']=True
    return report,write_audit(report,prediction_records(rows,metadata,selection,targets,mapping),mapping)


def print_summary(report,output):
    names=('accuracy','macro_f1','top5_accuracy','coverage','evaluated_instances')
    summary=dict(**output,format=FORMAT,status=report['status'],systems={k:{n:v[n] for n in names} for k,v in report['systems'].items()},
        new_best_head_fusion_beats_previous_soft_fusion_macro_f1=report['new_best_head_fusion_beats_previous_soft_fusion_macro_f1'],
        new_best_head_fusion_beats_raw_v3_macro_f1=report['new_best_head_fusion_beats_raw_v3_macro_f1'],
        change_accounting=report['change_accounting'],noun_v4_winner_changes=report['noun_v4_winner_changes'],scoreability=report['scoreability'],
        counts=report['counts'],training=False,video_encoder_executed=False,video_decoding=False,GT_used_for_routing=False,weights_tuned=False,thresholds_tuned=False,temperature_scaling=False)
    print(json.dumps(summary,indent=2,allow_nan=False))
    for key in ('largest_positive_f1_changes','largest_negative_f1_changes'):
        print(key+' vs previous soft fusion (up to10):')
        for row in report[key]:print(json.dumps({k:row[k] for k in ('official_action_id','label','support','previous_fusion_f1','new_fusion_f1','signed_difference')},separators=(',',':'),allow_nan=False))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',required=True,choices=('audit-best-head-soft-fusion',));parser.parse_args(argv)
    try:
        report,output=audit_best_head_soft_fusion();print_summary(report,output);return 0
    except Exception as error:
        print(json.dumps(dict(status='FAILED',error_type=type(error).__name__,error=str(error),training=False,video_encoder_executed=False,video_decoding=False)));return 1


if __name__=='__main__':raise SystemExit(main())
