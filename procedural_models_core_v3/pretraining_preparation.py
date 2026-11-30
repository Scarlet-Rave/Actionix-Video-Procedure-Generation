"""Metadata registration/readiness only. No decoder, extraction or training stage."""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
from integrity import ROOT, read, sha, digest, assert_ownership
import assembly_dataset as dataset
from checkpoint_preprocessing import checkpoint_directory, load_preprocessor, configured_preprocessor

EXPECTED = {'train': {'recordings':30, 'instances':8417}, 'val': {'recordings':11, 'instances':3493}}


def validate_registration(manifest, split, config, expected=EXPECTED):
    if config['active'] or manifest['active'] or manifest['selected_view'] != 'C10095_rgb' or split['selected_view'] != 'C10095_rgb':
        raise ValueError('Core must remain inactive and use C10095_rgb')
    if manifest['ownership_basis'] != 'official_fine_grained_csv' or split['ownership_basis'] != 'official_fine_grained_csv':
        raise ValueError('Official fine ownership must remain the master split')
    sources = split['selected_sources']
    owners = assert_ownership(sources + split['official_sequences'])
    if any(s['split'] not in ('train','val') or s['view'] != 'C10095_rgb' for s in sources):
        raise ValueError('Unexpected source split/view')
    source_by_record = {s['recording_id']:s for s in sources}
    if len(source_by_record) != len(sources):
        raise ValueError('Duplicate selected recording')
    seen = set(); counts = Counter()
    for row in manifest['fine_instances']:
        record = row['recording_id']; source = source_by_record.get(record)
        if source is None or row['source'] != source or row['split'] != owners[record] or row['view'] != 'C10095_rgb':
            raise ValueError('Fine instance source/view/split differs from locked ownership')
        if split['recording_ownership'].get(record) != row['split']:
            raise ValueError('Fine-master recording ownership differs')
        payload = {k:v for k,v in row.items() if k != 'instance_id'}
        if digest(payload) != row['instance_id'] or row['instance_id'] in seen:
            raise ValueError('Fine instance identity is corrupt/duplicated')
        seen.add(row['instance_id'])
        for label, size in config['fine_classes'].items():
            if type(row[label+'_id']) is not int or not 0 <= row[label+'_id'] < size:
                raise ValueError('Fine taxonomy ID out of range')
        if row['annotation_fps'] != 30 or row['frame_interval_semantics'] != 'inclusive' or row['start_frame'] < 0 or row['end_frame'] < row['start_frame']:
            raise ValueError('Invalid original fine annotation interval')
        if row['start_rational'] != [row['start_frame'],30] or row['end_rational'] != [row['end_frame']+1,30]:
            raise ValueError('Fine interval reconstruction differs')
        counts[row['split']] += 1
    for name, requirement in expected.items():
        records = sum(s['split']==name for s in sources)
        if counts[name] != requirement['instances'] or records != requirement['recordings']:
            raise ValueError(f'Registration counts differ for {name}: {records} recordings/{counts[name]} instances; expected {requirement}')
        stats = manifest['local_statistics'][name]
        if stats['fine_instances'] != counts[name] or stats['physical_recordings'] != records:
            raise ValueError('Manifest summary disagrees with registered rows')
    if sum(counts.values()) != len(manifest['fine_instances']) or set(counts) != set(expected):
        raise ValueError('Unexpected fine split')
    diagnostics = manifest['split_diagnostics']
    if any(diagnostics[k] for k in ('fine_split_overlap','source_sha_overlap','local_missing_fine_ownership')):
        raise ValueError('Core recording/source leakage or missing ownership')
    if manifest['blockers']:
        raise ValueError('Core metadata blocked: ' + str(manifest['blockers']))
    return {s:dict(recordings=expected[s]['recordings'],fine_instances=counts[s]) for s in expected}


def _json_bytes(value):
    return (json.dumps(value, indent=2, allow_nan=False)+'\n').encode('utf-8')


def _commit(updates):
    """Archive originals verbatim before replacing; re-lock all changed Core files."""
    old_lock = read(ROOT/'IMPLEMENTATION_LOCK.json')
    lock = deepcopy(old_lock)
    for path in sorted(ROOT.rglob('*')):
        if path.is_file() and not set(path.relative_to(ROOT).parts) & {'checkpoints','data','local_annotations','__pycache__'} and not path.name.endswith('.pending') and path.name != 'IMPLEMENTATION_LOCK.json':
            name = str(path.relative_to(ROOT))
            lock['files_sha256'][name] = hashlib.sha256(_json_bytes(updates[name])).hexdigest() if name in updates else sha(path)
    lock['inputs_sha256'] = updates['LOCAL_DATA_MANIFEST.json']['inputs_sha256']
    lock.setdefault('amendments',[]).append(dict(change='Checkpoint-owned preprocessing and validated fine registration; inactive metadata preparation only',
        prior_lock_archive='IMPLEMENTATION_LOCK.before-pretraining-preparation.json',
        prior_implementation_lock_sha256=sha(ROOT/'IMPLEMENTATION_LOCK.json'),video_decoding=False,inference=False,training=False))
    updates = dict(updates, **{'IMPLEMENTATION_LOCK.json':lock})
    original = {name:(ROOT/name).read_bytes() if (ROOT/name).exists() else None for name in updates}
    for name, data in original.items():
        if data is None:
            continue
        p = Path(name)
        archive = ROOT / (p.stem+'.before-pretraining-preparation'+p.suffix)
        if archive.exists() and archive.read_bytes() != data:
            raise ValueError('Prior preparation archive already exists; explicit new revision required: '+str(archive))
        if not archive.exists():
            with archive.open('xb') as f: f.write(data)
        lock['files_sha256'][str(archive.relative_to(ROOT))] = sha(archive)
    for name,value in updates.items():
        if name != 'IMPLEMENTATION_LOCK.json':
            lock['files_sha256'][name] = hashlib.sha256(_json_bytes(value)).hexdigest()
    try:
        for name, value in updates.items():
            path = ROOT/name; temporary = path.with_suffix(path.suffix+'.pending')
            temporary.write_bytes(_json_bytes(value)); os.replace(temporary,path)
    except Exception:
        for name,data in original.items():
            if data is not None: (ROOT/name).write_bytes(data)
        raise


def register_fine():
    """Explicit one-time registration, using official local CSVs and source attestations."""
    from videomae_model import checkpoint_contract, DEFAULT_CHECKPOINT_DIR
    config = deepcopy(read(ROOT/'CONFIG.json'))
    if config['active']:
        raise ValueError('Core must remain inactive')
    directory = checkpoint_directory(config) if config['backbone'].get('local_checkpoint') else DEFAULT_CHECKPOINT_DIR
    meta, _ = checkpoint_contract(directory)
    processor, preprocessing = load_preprocessor(directory,meta['files_sha256']['preprocessor_config.json'])
    config['backbone'].update(local_checkpoint=str(directory.relative_to(ROOT)) if directory.is_relative_to(ROOT) else str(directory),
        checkpoint_sha256=meta['weights_sha256'], checkpoint_files_sha256=meta['files_sha256'])
    config['clips'].update(mean=list(processor.image_mean),std=list(processor.image_std),
        preprocessing=dict(source='local_checkpoint',augmentation='none',deterministic_train=True,deterministic_val=True))
    manifest, split = dataset.inspect_local(config=config)
    validate_registration(manifest,split,config)
    manifest.update(status='READY_FOR_FEATURE_EXTRACTION_METADATA',preprocessing=preprocessing,
        checkpoint=dict(directory=str(directory),files_sha256=meta['files_sha256'],architecture='VideoMAE-S/16',feature_dimension=384,
            encoder_frozen=True,prior_cpu_load_verification='reported successful by user; readiness CLI independently rechecks without forward'),
        preparation_scope='annotation/config/hash registration only; no decoder/model forward/training')
    manifest['inputs_sha256'][str(ROOT/'CONFIG.json')] = hashlib.sha256(_json_bytes(config)).hexdigest()
    for name,value in meta['files_sha256'].items():
        manifest['inputs_sha256'][str(directory/name)] = value
    report = dict(status=manifest['status'],counts=validate_registration(manifest,split,config),
        preprocessing=preprocessing,checkpoint_files_sha256=meta['files_sha256'],
        no_split_leakage=True,selected_view='C10095_rgb',core_active=False,
        video_decoding=False,model_inference=False,feature_extraction=False,training=False)
    _commit({'CONFIG.json':config,'LOCAL_DATA_MANIFEST.json':manifest,'SPLIT_LOCK.json':split,'PREPARATION_REPORT.json':report})
    return report


def readiness(verify_encoder=True):
    """Read-only; optional manual CPU weight load. Never requests or decodes a video."""
    from videomae_model import checkpoint_contract, verify_checkpoint
    dataset.check()  # Existing implementation, source-report, annotation and preservation hashes.
    config = read(ROOT/'CONFIG.json'); manifest = read(ROOT/'LOCAL_DATA_MANIFEST.json'); split = read(ROOT/'SPLIT_LOCK.json')
    counts = validate_registration(manifest,split,config)
    directory = checkpoint_directory(config)
    meta, _ = checkpoint_contract(directory)
    if meta['files_sha256'] != config['backbone']['checkpoint_files_sha256'] or meta['weights_sha256'] != config['backbone']['checkpoint_sha256']:
        raise ValueError('Configured pretrained checkpoint hash differs')
    if manifest['checkpoint']['files_sha256'] != meta['files_sha256']:
        raise ValueError('Registered checkpoint hash differs')
    _, preprocessing = configured_preprocessor(config)
    if manifest['preprocessing'] != preprocessing or not meta['core_normalization_matches_checkpoint']:
        raise ValueError('Registered preprocessing differs from checkpoint')
    verification = verify_checkpoint(directory) if verify_encoder else None
    if verification and (not verification['encoder_frozen'] or not verification['encoder_eval'] or verification['forward_pass_ran']):
        raise ValueError('Pretrained encoder verification failed')
    return dict(status='READY_FOR_FEATURE_EXTRACTION' if verify_encoder else 'READY_FOR_FEATURE_EXTRACTION_METADATA',
        annotations_registered=True,counts=counts,selected_view='C10095_rgb',no_split_leakage=True,
        preprocessing_matches_checkpoint=True,core_normalization_matches_checkpoint=True,
        preprocessing=preprocessing['settings'],checkpoint_verified=bool(verification),
        checkpoint_verification=verification,core_active=False,
        video_decoding=False,model_inference=False,feature_extraction=False,training=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',required=True,choices=('register-fine','readiness'))
    args=parser.parse_args(argv)
    try:
        result=register_fine() if args.stage=='register-fine' else readiness()
    except (OSError,ValueError,RuntimeError,TypeError,KeyError) as error:
        print(json.dumps(dict(status='BLOCKED',error=str(error),video_decoding=False,model_inference=False,training=False)))
        return 1
    print(json.dumps(result,indent=2,allow_nan=False));return 0


if __name__=='__main__':raise SystemExit(main())
