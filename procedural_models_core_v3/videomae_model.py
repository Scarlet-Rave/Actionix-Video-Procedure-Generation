"""VideoMAE-S/16 adapter: local Hugging Face .bin directory or legacy encoder manifest."""
import math
from pathlib import Path
import torch
from torch import nn
from integrity import ROOT, read, sha

DEFAULT_CHECKPOINT_DIR = ROOT / 'checkpoints/videomae-small-finetuned-ssv2'
HF_FORMAT = 'huggingface-VideoMAEModel-local-v1'
UNUSED_SSV2_KEYS = {'classifier.weight', 'classifier.bias', 'fc_norm.weight', 'fc_norm.bias'}


def small_config_values():
    cfg = read(ROOT / 'CONFIG.json')['backbone']
    keys = ('hidden_size', 'num_hidden_layers', 'num_attention_heads', 'intermediate_size',
            'image_size', 'patch_size', 'tubelet_size', 'num_frames', 'layer_norm_eps', 'qkv_bias', 'use_mean_pooling')
    return {k: cfg[k] for k in keys}


def checkpoint_contract(manifest_path):
    """Preserve the legacy manifest interface; also accept an existing local HF directory."""
    path = Path(manifest_path).expanduser()
    if path.is_dir():
        return _huggingface_contract(path)
    if not path.is_file():
        raise FileNotFoundError('Local VideoMAE-S checkpoint directory/manifest missing: ' + str(path) + '; no download/random fallback')
    meta = read(path)
    if meta.get('architecture') != 'VideoMAE-S/16' or meta.get('format') != 'transformers-VideoMAEModel-encoder-v1':
        raise ValueError('Requires a converted VideoMAE-S encoder; Base/V-JEPA/R3D/official unconverted .pth are not interchangeable')
    if meta.get('config') != small_config_values():
        raise ValueError('VideoMAE-S geometry/config mismatch')
    preprocessing = read(ROOT / 'CONFIG.json')['clips']
    if meta.get('mean') != preprocessing['mean'] or meta.get('std') != preprocessing['std']:
        raise ValueError('Pretrained preprocessing mismatch; do not assume normalization')
    weights = (path.parent / meta['weights_file']).resolve()
    if not weights.is_relative_to(path.parent.resolve()) or weights.suffix != '.safetensors':
        raise ValueError('Only local safetensors inside checkpoint directory accepted')
    if not weights.is_file() or sha(weights) != meta['weights_sha256']:
        raise ValueError('VideoMAE-S pretrained payload missing/SHA mismatch')
    return meta, weights


def _huggingface_contract(directory):
    """Read local metadata/hashes only. Never resolve a Hub ID or fetch missing files."""
    directory = Path(directory).resolve()
    required = ('config.json', 'preprocessor_config.json', 'pytorch_model.bin')
    missing = [name for name in required if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError('Incomplete local VideoMAE checkpoint; missing: ' + ', '.join(missing) + '; automatic downloads disabled')
    cfg = read(directory / 'config.json'); processor = read(directory / 'preprocessor_config.json')
    if cfg.get('model_type') != 'videomae' or not set(cfg.get('architectures', [])).issubset({'VideoMAEForVideoClassification', 'VideoMAEModel'}):
        raise ValueError('Incompatible checkpoint: expected Hugging Face VideoMAE Small config')
    expected = dict(hidden_size=384, num_hidden_layers=12, intermediate_size=1536,
                    num_frames=16, image_size=224, patch_size=16, tubelet_size=2)
    differences = {k:dict(expected=v, actual=cfg.get(k)) for k,v in expected.items() if cfg.get(k) != v}
    if differences or cfg.get('num_channels', 3) != 3:
        raise ValueError('Incompatible VideoMAE-S/16 geometry: ' + str(differences or {'num_channels':cfg.get('num_channels')}))
    heads = cfg.get('num_attention_heads')
    if type(heads) is not int or heads <= 0 or 384 % heads:
        raise ValueError('Invalid VideoMAE Small attention-head configuration')
    if cfg.get('use_mean_pooling') is not True or cfg.get('auto_map'):
        raise ValueError('Unsupported VideoMAE pooling/remote-code configuration')
    # Preserve the downloaded epsilon/head count. Do not overwrite them with
    # Core's provisional architecture settings (the selected official tag uses 16 heads).
    for field in ('image_mean', 'image_std'):
        values = processor.get(field)
        if not isinstance(values, list) or len(values) != 3 or any(not isinstance(v,(int,float)) or not math.isfinite(v) for v in values):
            raise ValueError('Invalid checkpoint preprocessing: ' + field)
    if min(processor['image_std']) <= 0 or processor.get('do_normalize') is not True:
        raise ValueError('Unsupported checkpoint normalization')
    weights = directory / 'pytorch_model.bin'
    if not weights.stat().st_size:
        raise ValueError('Empty pytorch_model.bin; download the actual model weights')
    with weights.open('rb') as f:
        if f.read(100).startswith(b'version https://git-lfs.github.com/spec/'):
            raise ValueError('pytorch_model.bin is a Git LFS pointer, not the model weights')
    hashes = {name:sha(directory / name) for name in required}
    core_clips = read(ROOT / 'CONFIG.json')['clips']
    meta = dict(architecture='VideoMAE-S/16', format=HF_FORMAT, directory=str(directory),
        config=cfg, preprocessing=processor, files_sha256=hashes, weights_sha256=hashes['pytorch_model.bin'],
        mean=processor['image_mean'], std=processor['image_std'],
        core_normalization_matches_checkpoint=core_clips['mean'] == processor['image_mean'] and core_clips['std'] == processor['image_std'])
    return meta, weights


def _load_huggingface_encoder(meta):
    """Fixed Transformers classes, explicit local path, CPU FP32, complete encoder only."""
    from transformers import VideoMAEConfig, VideoMAEModel, VideoMAEImageProcessor
    directory = meta['directory']
    try:
        cfg = VideoMAEConfig.from_pretrained(directory, local_files_only=True)
        processor = VideoMAEImageProcessor.from_pretrained(directory, local_files_only=True)
        encoder, info = VideoMAEModel.from_pretrained(directory, config=cfg, local_files_only=True,
            use_safetensors=False, torch_dtype=torch.float32, output_loading_info=True,
            ignore_mismatched_sizes=False)
    except (OSError, ValueError, RuntimeError, TypeError) as error:
        raise ValueError('Local VideoMAE-S checkpoint could not be loaded; no download/random fallback: ' + str(error)) from error
    unexpected = set(info.get('unexpected_keys', [])) - UNUSED_SSV2_KEYS
    if info.get('missing_keys') or info.get('mismatched_keys') or info.get('error_msgs') or unexpected:
        raise ValueError('Incomplete/incompatible pretrained encoder; refusing initialized fallback: ' + str(info))
    # Refuse a payload/config that changed between inspection and weight loading.
    for name, expected in meta['files_sha256'].items():
        if sha(Path(directory) / name) != expected:
            raise ValueError('Local checkpoint changed during loading: ' + name)
    return encoder, processor, info


class VideoMAESmall(nn.Module):
    """Frozen 384-D encoder. Construction requires verified pretrained local weights."""
    def __init__(self, checkpoint_manifest):
        super().__init__()
        meta, path = checkpoint_contract(checkpoint_manifest)
        self.image_processor = None
        if meta['format'] == HF_FORMAT:
            self.encoder, self.image_processor, info = _load_huggingface_encoder(meta)
        else:
            from transformers import VideoMAEConfig, VideoMAEModel
            from safetensors.torch import load_file
            cfg = VideoMAEConfig(**small_config_values())
            self.encoder = VideoMAEModel(cfg)
            state = load_file(str(path), device='cpu')
            self.encoder.load_state_dict(state, strict=True)
            info = {}
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)
        self.encoder.eval()
        self.provenance = dict(architecture=meta['architecture'], checkpoint_sha256=meta['weights_sha256'],
                               feature_dimension=384, preprocessing_sha256=sha(ROOT / 'CONFIG.json'))
        if meta['format'] == HF_FORMAT:
            self.provenance.update(checkpoint_files_sha256=meta['files_sha256'],
                checkpoint_config_sha256=meta['files_sha256']['config.json'],
                checkpoint_preprocessor_sha256=meta['files_sha256']['preprocessor_config.json'],
                checkpoint_num_attention_heads=meta['config']['num_attention_heads'],
                core_normalization_matches_checkpoint=meta['core_normalization_matches_checkpoint'],
                ignored_task_head_keys=info.get('unexpected_keys', []), ssv2_classifier_used=False,
                input_contract='Already-preprocessed [B,16,3,224,224] tensors; Core dataset uses the hash-pinned local checkpoint image processor.')

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, pixels):
        if pixels.ndim != 5 or tuple(pixels.shape[1:]) != (16, 3, 224, 224) or pixels.shape[0] != 1:
            raise ValueError('Expected laptop batch [1,16,3,224,224]')
        if not torch.isfinite(pixels).all():
            raise ValueError('Nonfinite VideoMAE input')
        device = next(self.encoder.parameters()).device.type
        with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.float16, enabled=device == 'cuda'):
            tokens = self.encoder(pixel_values=pixels).last_hidden_state
        # Encoder features only. Task-specific layers are separately trained and checkpointed.
        return tokens.float().mean(dim=1)


def verify_checkpoint(directory):
    """Manual CPU weight-load verification only. No forward pass or video access."""
    model = VideoMAESmall(directory)
    return dict(status='VERIFIED_ENCODER_LOAD_NO_INFERENCE', checkpoint_directory=str(Path(directory).resolve()),
        architecture='VideoMAE-S/16', frames=16, feature_dimension=384,
        encoder_eval=not model.encoder.training, encoder_frozen=all(not p.requires_grad for p in model.encoder.parameters()),
        device=next(model.encoder.parameters()).device.type, ssv2_classifier_used=False,
        provenance=model.provenance, forward_pass_ran=False, video_decoded=False, training=False)


def main(argv=None):
    import argparse
    import json
    parser = argparse.ArgumentParser(description='Verify a LOCAL VideoMAE-S checkpoint on CPU without inference or downloads.')
    parser.add_argument('--stage', required=True, choices=('verify-checkpoint',))
    parser.add_argument('--checkpoint-dir', type=Path, default=DEFAULT_CHECKPOINT_DIR)
    args = parser.parse_args(argv)
    try:
        result = verify_checkpoint(args.checkpoint_dir)
    except (OSError, ValueError, RuntimeError, TypeError) as error:
        print(json.dumps(dict(status='FAILED', error=str(error), forward_pass_ran=False)))
        return 1
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
