"""Checkpoint-owned RGB preprocessing; metadata loading only, never model loading."""
from pathlib import Path
from integrity import ROOT, read, sha, digest


def checkpoint_directory(config=None, root=ROOT):
    config = config or read(root / 'CONFIG.json')
    value = config['backbone'].get('local_checkpoint')
    if not value:
        raise FileNotFoundError('No local VideoMAE checkpoint configured')
    path = Path(value).expanduser()
    path = path if path.is_absolute() else root / path
    if not path.is_dir():
        raise FileNotFoundError('Local VideoMAE directory missing: ' + str(path))
    return path.resolve()


def load_preprocessor(directory, expected_sha=None):
    """Use Transformers' defaults for absent optional fields in official JSON."""
    from transformers import VideoMAEImageProcessor
    path = Path(directory).resolve()
    processor_file = path / 'preprocessor_config.json'
    before = sha(processor_file)
    if expected_sha and before != expected_sha:
        raise ValueError('Checkpoint preprocessor SHA mismatch')
    processor = VideoMAEImageProcessor.from_pretrained(str(path), local_files_only=True)
    if sha(processor_file) != before:
        raise ValueError('Checkpoint preprocessor changed during loading')
    settings = {k: getattr(processor, k) for k in (
        'do_resize', 'size', 'resample', 'do_center_crop', 'crop_size',
        'do_rescale', 'rescale_factor', 'do_normalize', 'image_mean', 'image_std')}
    settings['resample'] = int(settings['resample'])
    # This branch expects pretrained Small 224px RGB input, not a silent override.
    if not settings['do_resize'] or not settings['do_center_crop'] or settings['crop_size'] != {'height':224, 'width':224}:
        raise ValueError('Checkpoint resize/crop incompatible with Core VideoMAE-S input')
    if not settings['do_rescale'] or not settings['do_normalize']:
        raise ValueError('Checkpoint must define RGB rescaling/normalization')
    import math
    if not math.isfinite(settings['rescale_factor']) or settings['rescale_factor'] <= 0:
        raise ValueError('Invalid checkpoint rescale factor')
    for field in ('image_mean', 'image_std'):
        values = settings[field]
        if len(values) != 3 or any(not math.isfinite(v) for v in values):
            raise ValueError('Invalid checkpoint RGB ' + field)
    if min(settings['image_std']) <= 0:
        raise ValueError('Invalid checkpoint RGB standard deviation')
    contract = dict(source=str(processor_file), source_sha256=before, settings=settings,
        frames=16, input_layout='T,H,W,RGB uint8', output_layout='T,C,H,W float32',
        batched_model_layout='B,T,C,H,W', augmentation='none; deterministic frozen-feature preparation')
    contract['identity_sha256'] = digest(contract)
    return processor, contract


def configured_preprocessor(config=None, root=ROOT):
    config = config or read(root / 'CONFIG.json')
    if config['clips']['frames'] != 16 or config['backbone']['num_frames'] != 16:
        raise ValueError('Core VideoMAE requires exactly 16 frames')
    policy = config['clips'].get('preprocessing', {})
    if policy.get('source') != 'local_checkpoint':
        raise ValueError('Core preprocessing must use the local checkpoint processor')
    expected = config['backbone'].get('checkpoint_files_sha256', {}).get('preprocessor_config.json')
    if not expected:
        raise ValueError('Checkpoint preprocessor must be hash-pinned')
    processor, contract = load_preprocessor(checkpoint_directory(config, root), expected)
    if config['clips']['mean'] != contract['settings']['image_mean'] or config['clips']['std'] != contract['settings']['image_std']:
        raise ValueError('Core normalization metadata differs from checkpoint')
    return processor, contract


def preprocess_clip(frames, processor):
    """Synthetic-testable conversion; caller alone controls explicit video decoding."""
    import numpy as np
    import torch
    if len(frames) != 16 or any(f.ndim != 3 or f.shape[-1] != 3 or f.dtype != np.uint8 for f in frames):
        raise ValueError('Expected 16 unscaled RGB uint8 frames')
    # Keep the checkpoint's per-frame transforms unchanged; stack their NumPy
    # outputs once instead of torch.tensor(list-of-arrays)' slow element loop.
    processed = processor(list(frames), return_tensors=None, input_data_format='channels_last')['pixel_values']
    if len(processed) != 1:
        raise ValueError('Checkpoint preprocessing must return exactly one clip')
    array = np.ascontiguousarray(np.stack(processed[0], axis=0), dtype=np.float32)
    pixels = torch.from_numpy(array)
    if tuple(pixels.shape) != (16,3,224,224) or not torch.isfinite(pixels).all():
        raise ValueError('Checkpoint preprocessing returned invalid VideoMAE tensor')
    return pixels
