"""Single frozen encoder pass; use the existing Core timing/preprocess/pools."""
from fractions import Fraction


class ClipDecodingError(ValueError):
    pass


def core_clip_times(start, end, config, clip_times):
    # clip_times has a dataset-only split gate. This constant is an arithmetic
    # compatibility sentinel, NEVER a dataset assignment or annotation/GT input.
    a, b = Fraction(str(start)), Fraction(str(end))
    sample = dict(split='val', start_rational=[a.numerator,a.denominator],
                  end_rational=[b.numerator,b.denominator])
    return clip_times(sample, seconds=config['clips']['seconds'], count=config['clips']['frames'])


def reconstruction_checks(features, tolerance):
    import torch
    expected = {'verb_feature':(384,), 'action_feature':(8,384), 'noun_feature':(8,2,2,384)}
    for name, shape in expected.items():
        value = features[name]
        if tuple(value.shape) != shape or value.dtype != torch.float32 or not torch.isfinite(value).all():
            raise ValueError('Invalid frozen feature representation: '+name)
    pairs = {'spatial_to_temporal':(features['noun_feature'].mean(dim=(1,2)),features['action_feature']),
             'temporal_to_vector':(features['action_feature'].mean(dim=0),features['verb_feature'])}
    result = {}
    for name, (actual, reference) in pairs.items():
        passed = bool(torch.allclose(actual, reference, rtol=tolerance['rtol'], atol=tolerance['atol']))
        result[name] = dict(passed=passed, max_abs_diff=float((actual-reference).abs().max()), **tolerance)
    if not all(v['passed'] for v in result.values()):
        raise ValueError('Same-pass VideoMAE reconstruction consistency failed')
    return result


def pool_hidden_once(tokens, grid, temporal_module, spatial_module, tolerance):
    import torch
    if tokens.dtype not in (torch.float16,torch.float32,torch.bfloat16):
        raise ValueError('Encoder hidden tokens must be floating point')
    if tuple(tokens.shape)!=(1,1568,384): raise ValueError('Expected one full [1,1568,384] hidden tensor')
    spatial_module.validate_geometry(grid)
    # Each originates directly from the SAME hidden tokens, not another feature.
    with torch.inference_mode():
        vector = tokens.float().mean(dim=1)
        temporal = temporal_module.spatial_pool_tokens(tokens, grid)
        spatial = spatial_module.quadrant_pool_tokens(tokens, grid)
    features = dict(verb_feature=vector[0].detach().cpu().float(),
                    action_feature=temporal[0].detach().cpu().float(),
                    noun_feature=spatial[0].detach().cpu().float())
    checks = reconstruction_checks(features, tolerance)
    return {k:v.numpy() for k,v in features.items()}, checks


class CoreVideoMAEFeatures:
    def __init__(self, core, device):
        import importlib
        import torch
        self.device = torch.device(device)
        self.dataset = importlib.import_module('assembly_dataset')
        self.preprocessing = importlib.import_module('checkpoint_preprocessing')
        self.temporal = importlib.import_module('temporal_videomae')
        self.spatial = importlib.import_module('spatiotemporal_videomae')
        for module in (self.dataset,self.preprocessing,self.temporal,self.spatial):
            from pathlib import Path
            if Path(module.__file__).resolve().parent != core.resolve():
                raise ValueError('Incorrect Core VideoMAE helper module origin')
        from integrity import read
        self.config = read(core/'CONFIG.json')
        self.tolerance = read(core/'SPATIOTEMPORAL_FULL_POLICY.json')['reconstruction']
        if self.tolerance != {'rtol':1e-5,'atol':1e-6}: raise ValueError('Frozen reconstruction tolerance differs')
        self.processor, self.preprocessing_contract = self.preprocessing.configured_preprocessor(self.config,core)
        settings = self.preprocessing_contract['settings']
        if (settings['size'] not in (224,{'shortest_edge':224}) or settings['resample'] != 2
                or settings['rescale_factor'] != 1/255
                or settings['image_mean'] != [.485,.456,.406] or settings['image_std'] != [.229,.224,.225]):
            raise ValueError('Frozen checkpoint preprocessing contract differs')
        directory = self.preprocessing.checkpoint_directory(self.config,core)
        self.model = self.temporal.TemporalVideoMAE(directory).to(self.device).requires_grad_(False).eval()
        if any(p.dtype!=torch.float32 or p.requires_grad for p in self.model.parameters()):
            raise ValueError('VideoMAE must retain frozen FP32 parameters')
        self.grid = self.spatial.validate_geometry(self.model.grid)

    def extract(self, path, start, end):
        import torch
        lo, hi, targets = core_clip_times(start,end,self.config,self.dataset.clip_times)
        try: frames, pts, padding = self.dataset.decode_clip(path,lo,hi,targets)
        except Exception as error:
            raise ClipDecodingError('Unable to decode in-interval frames with frozen PTS sampling') from error
        if (len(frames)!=16 or len(pts)!=16 or len(padding)!=16
                or any(not lo <= t < hi for t in pts) or any(b<a for a,b in zip(pts,pts[1:]))):
            raise ValueError('Frozen decoder frame count/PTS contract differs')
        pixels = self.preprocessing.preprocess_clip(frames,self.processor).unsqueeze(0).to(self.device)
        self.model.eval()
        with torch.inference_mode(), torch.autocast(device_type=self.device.type, dtype=torch.float16,
                                                    enabled=self.device.type=='cuda'):
            # Exactly ONE encoder forward; the task-specific SSV2 head is unused.
            tokens = self.model.backbone.encoder(pixel_values=pixels).last_hidden_state
            features, checks = pool_hidden_once(tokens,self.grid,self.temporal,self.spatial,self.tolerance)
        identity = dict(verb_shape=[384],action_shape=[8,384],noun_shape=[8,2,2,384],dtype='float32',
                        reconstruction_checks_passed=True,reconstruction=checks,encoder_forward_count=1,
                        checkpoint_sha256=self.config['backbone']['checkpoint_sha256'],
                        preprocessing_sha256=self.preprocessing_contract['identity_sha256'],
                        precision='fp32_parameters_cuda_fp16_autocast' if self.device.type=='cuda' else 'cpu_fp32')
        return features, dict(start=lo,end=hi,frames=16,target_timestamps_seconds=targets,
                              decoded_pts_seconds=[float(t) for t in pts],repeated_frame_padding=padding), identity

    def close(self):
        import gc
        import torch
        self.model = None; self.processor = None; gc.collect()
        if self.device.type=='cuda': torch.cuda.empty_cache()
