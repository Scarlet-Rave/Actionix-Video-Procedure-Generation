"""Read-only full-cache label audit; the sole output is a separate Core JSON report."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import statistics
from integrity import ROOT, read, sha, digest, assert_ownership
from annotation_parser import taxonomy, FINE_COUNTS
import feature_extraction as features

REPORT_NAME = 'LABEL_DISTRIBUTION_AUDIT.json'
# Audit-only additions may change today's implementation lock. The actual
# feature producer must still match every extraction/data/label semantic input.
PRODUCER_FILES = ('feature_extraction.py','assembly_dataset.py','checkpoint_preprocessing.py',
    'videomae_model.py','annotation_parser.py','integrity.py','split_ownership.py',
    'pretraining_preparation.py','CONFIG.json','LOCAL_DATA_MANIFEST.json','SPLIT_LOCK.json')


def _hashes(lock):
    return {name.replace('\\','/'):value for name,value in lock['files_sha256'].items()}


def load_audit_context(output):
    """Registered metadata/code only: never read source video or checkpoint weights."""
    config=read(ROOT/'CONFIG.json');manifest=read(ROOT/'LOCAL_DATA_MANIFEST.json');split=read(ROOT/'SPLIT_LOCK.json')
    current=read(ROOT/'IMPLEMENTATION_LOCK.json')
    for name,expected in current['files_sha256'].items():
        path=(ROOT/name).resolve()
        if not path.is_relative_to(ROOT.resolve()) or sha(path)!=expected:
            raise ValueError('Current Core implementation/metadata hash differs: '+name)
    plan=read(output/'FULL_PLAN.json')
    producer_sha=plan['identity']['implementation_lock_sha256']
    producer_path=next((p for p in sorted(ROOT.glob('IMPLEMENTATION_LOCK*.json')) if sha(p)==producer_sha),None)
    if producer_path is None:
        raise ValueError('Original full-cache producer lock missing/SHA mismatch; no identity override')
    producer=read(producer_path);producer_files=_hashes(producer)
    for name in PRODUCER_FILES:
        if producer_files.get(name)!=sha(ROOT/name):
            raise ValueError('Cache producer is incompatible with current extraction/data semantics: '+name)
    from pretraining_preparation import validate_registration
    validate_registration(manifest,split,config)
    preprocessing=manifest['preprocessing']
    if digest({k:v for k,v in preprocessing.items() if k!='identity_sha256'})!=preprocessing['identity_sha256']:
        raise ValueError('Registered preprocessing identity corrupt')
    expected_identity=dict(generation=config['generation'],manifest_sha256=sha(ROOT/'LOCAL_DATA_MANIFEST.json'),
        split_lock_sha256=sha(ROOT/'SPLIT_LOCK.json'),config_sha256=sha(ROOT/'CONFIG.json'),
        implementation_lock_sha256=producer_sha,checkpoint_files_sha256=config['backbone']['checkpoint_files_sha256'],
        preprocessing_sha256=preprocessing['identity_sha256'],feature_backbone='VideoMAE-S/16',feature_dimension=384,
        frames=16,batch_size=1,feature_dtype='float32',pooling='encoder last_hidden_state float32 mean over tokens; no SSV2 head')
    if plan['identity']!=expected_identity:
        raise ValueError('Full-cache identity differs from registered config/checkpoint/preprocessing/source metadata')
    actions=(Path(manifest['fine_annotation_root'])/'actions.csv').resolve()
    expected=manifest['inputs_sha256'].get(str(actions))
    if not expected or sha(actions)!=expected or producer['inputs_sha256'].get(str(actions))!=expected:
        raise ValueError('Official fine actions.csv hash differs from registered producer input')
    labels=taxonomy(actions,'fine')
    context=dict(config=config,manifest=manifest,identity=expected_identity)
    expected_plan,rows=features.make_full_plan(context)
    if plan!=expected_plan:raise ValueError('Full-cache plan differs from exact registered TRAIN/VAL instances')
    return context,plan,rows,labels,dict(actions_csv=str(actions),actions_csv_sha256=expected,
        producer_lock=str(producer_path),producer_lock_sha256=producer_sha,
        current_audit_lock_sha256=sha(ROOT/'IMPLEMENTATION_LOCK.json'),
        producer_extraction_semantics_unchanged=True)


def validate_labels(row,labels):
    for kind,size in FINE_COUNTS.items():
        value=row.get(kind+'_id')
        if type(value) is not int or not 0<=value<size:
            raise ValueError(f'Invalid {kind}_id: {value!r}; expected official 0..{size-1}')
    action=labels['actions'].get(row['action_id'])
    if action is None:raise ValueError('Action ID missing from official actions.csv')
    if (row['verb_id'],row['noun_id'])!=(action['verb_id'],action['noun_id']):
        raise ValueError(f'Action/verb/noun inconsistency: action_id={row["action_id"]}, '
            f'verb_id={row["verb_id"]}, noun_id={row["noun_id"]}; '
            f'expected verb_id={action["verb_id"]}, noun_id={action["noun_id"]}')


def split_integrity(rows):
    sets={s:{'instance_ids':set(),'recordings':set(),'source_hashes':set(),'intervals':set()} for s in ('train','val')}
    for row in rows:
        values=sets[row['split']]
        if row['instance_id'] in values['instance_ids']:raise ValueError('Duplicate instance: '+row['instance_id'])
        values['instance_ids'].add(row['instance_id']);values['recordings'].add(row['recording_id'])
        values['source_hashes'].add(row['source']['source_sha256'])
        values['intervals'].add((row['source']['source_sha256'],row['view'],row['start_frame'],row['end_frame']))
    overlap={name:len(sets['train'][name]&sets['val'][name]) for name in sets['train']}
    if any(overlap.values()):raise ValueError('TRAIN/VAL instance/recording/source/interval leakage: '+str(overlap))
    assert_ownership([dict(recording_id=r['recording_id'],split=r['split'],source_sha256=r['source']['source_sha256']) for r in rows])
    return dict(no_leakage=True,overlap_counts=overlap,
        recording_counts={s:len(v['recordings']) for s,v in sets.items()},
        policy='Whole recordings/views and overlapping intervals remain in their official split')


def _name(labels,kind,class_id):
    return labels['actions'][class_id]['action'] if kind=='action' else labels[kind+'s'][class_id]


def distribution(counter,labels,kind):
    counts=list(counter.values());minimum=min(counts) if counts else None
    def item(class_id):return dict(class_id=class_id,label=_name(labels,kind,class_id),instances=counter[class_id])
    return dict(instance_total=sum(counts),represented_class_count=len(counter),
        unrepresented_class_count=FINE_COUNTS[kind]-len(counter),
        instances_per_represented_class=dict(minimum=minimum,median=statistics.median(counts) if counts else None,
            mean=statistics.mean(counts) if counts else None,maximum=max(counts) if counts else None),
        classes_by_support=dict(one=sum(c==1 for c in counts),two_to_four=sum(2<=c<=4 for c in counts),
            five_to_nine=sum(5<=c<=9 for c in counts),ten_to_nineteen=sum(10<=c<=19 for c in counts),
            twenty_or_more=sum(c>=20 for c in counts)),
        top_20=[item(i) for i in sorted(counter,key=lambda i:(-counter[i],i))[:20]],
        rarest_represented_classes=[item(i) for i in sorted(counter) if counter[i]==minimum],
        class_imbalance_ratio=max(counts)/minimum if counts else None,
        imbalance_definition='maximum/minimum support among represented classes; zero-support classes excluded',
        class_support=[item(i) for i in sorted(counter)])


def build_distributions(rows,labels):
    result={}
    for kind,size in FINE_COUNTS.items():
        counters={s:Counter(r[kind+'_id'] for r in rows if r['split']==s) for s in ('train','val')}
        a,b=set(counters['train']),set(counters['val'])
        def classes(ids):
            return dict(class_count=len(ids),classes=[dict(class_id=i,label=_name(labels,kind,i),
                train_instances=counters['train'][i],val_instances=counters['val'][i]) for i in sorted(ids)])
        result[kind]=dict(taxonomy_size=size,train=distribution(counters['train'],labels,kind),
            val=distribution(counters['val'],labels,kind),shared=classes(a&b),val_unseen_in_train=classes(b-a),train_only=classes(a-b))
    return result


def audit_labels(output=features.DEFAULT_FULL_OUTPUT):
    """Only cache/metadata reads; write one JSON report outside the cache afterward."""
    report_path=ROOT/REPORT_NAME
    report=dict(stage='audit-labels',status='FAILED',audit_timestamp_utc=datetime.now(timezone.utc).isoformat(),
        report_path=str(report_path),feature_cache_modified=False,encoder_ran=False,video_decoding=False,training=False,
        errors=[],distributions=None)
    try:
        output=features.output_directory(output)
        with features.resumable_run(output,read_only=True):
            context,plan,rows,labels,binding=load_audit_context(output)
            report.update(binding,feature_cache=str(output),plan_sha256=plan['plan_sha256'],
                taxonomy_sizes=labels['counts'],registered_instance_totals={s:sum(r['split']==s for r in rows) for s in features.FULL_COUNTS})
            report['split_integrity']=split_integrity(rows)
            valid=[]
            for row in rows:
                try:
                    meta=features.verify_entry(output/row['split']/row['instance_id'],row,plan,context)
                    validate_labels(row,labels)
                    validate_labels(meta['instance'],labels)
                    valid.append(meta['instance'])
                except Exception as error:
                    report['errors'].append(dict(instance_id=row['instance_id'],split=row['split'],
                        error_type=type(error).__name__,error=str(error)))
            report['verified_valid_label_totals']={s:sum(r['split']==s for r in valid) for s in features.FULL_COUNTS}
            inventory=features.cache_inventory(output,rows);report.update(inventory)
            if inventory['unexpected_cache_entries'] or inventory['observed_entry_counts']!=features.FULL_COUNTS:
                report['errors'].append(dict(error='Unexpected/missing/wrong-split cache entries or counts'))
            if report['verified_valid_label_totals']!=features.FULL_COUNTS:
                report['errors'].append(dict(error='Valid feature/label totals differ from exact required TRAIN/VAL counts'))
            if not report['errors']:
                report['distributions']=build_distributions(valid,labels);report['status']='PASS'
    except Exception as error:
        report['errors'].append(dict(error_type=type(error).__name__,error=str(error)))
    features._atomic_json(report_path,report)
    return report


def main(argv=None):
    import json
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',required=True,choices=('audit-labels',))
    parser.add_argument('--cache-dir',type=Path,default=features.DEFAULT_FULL_OUTPUT)
    args=parser.parse_args(argv)
    report=audit_labels(args.cache_dir)
    print(json.dumps({k:report[k] for k in ('stage','status','report_path','errors')},indent=2))
    return 0 if report['status']=='PASS' else 1


if __name__=='__main__':raise SystemExit(main())
