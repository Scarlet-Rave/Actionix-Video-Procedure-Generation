"""Frozen local VideoMAE adapter preserving tubelet time; original adapter unchanged."""
import torch
from torch import nn
from videomae_model import VideoMAESmall


def _pair(value,name):
    values=[value,value] if type(value) is int else list(value) if isinstance(value,(list,tuple)) else []
    if len(values)!=2 or any(type(v) is not int or v<=0 for v in values):raise ValueError('Invalid checkpoint '+name)
    return values


def infer_token_grid(config):
    cfg=config if isinstance(config,dict) else config.to_dict()
    frames,tubelet,hidden=(cfg[k] for k in ('num_frames','tubelet_size','hidden_size'))
    if any(type(v) is not int or v<=0 for v in (frames,tubelet,hidden)) or frames%tubelet:
        raise ValueError('Frame/tubelet/hidden geometry is invalid or non-divisible')
    image=_pair(cfg['image_size'],'image_size');patch=_pair(cfg['patch_size'],'patch_size')
    if any(a%b for a,b in zip(image,patch)):raise ValueError('Image/patch grid must divide exactly')
    height,width=(a//b for a,b in zip(image,patch));time=frames//tubelet
    return dict(num_frames=frames,tubelet_size=tubelet,image_size=image,patch_size=patch,
        temporal_steps=time,spatial_height=height,spatial_width=width,spatial_tokens=height*width,
        total_tokens=time*height*width,hidden_size=hidden,token_order='T,H,W,D')


def spatial_pool_tokens(tokens,grid):
    if tokens.ndim!=3 or tokens.shape[1:]!=(grid['total_tokens'],grid['hidden_size']):
        raise ValueError('Unexpected token count/dimension; no masked-token or CLS-token fallback')
    if not torch.isfinite(tokens).all():raise ValueError('Nonfinite encoder tokens')
    shape=(len(tokens),grid['temporal_steps'],grid['spatial_height'],grid['spatial_width'],grid['hidden_size'])
    return tokens.float().reshape(shape).mean(dim=(2,3))


class TemporalVideoMAE(nn.Module):
    def __init__(self,directory):
        super().__init__()
        self.backbone=VideoMAESmall(directory)
        self.grid=infer_token_grid(self.backbone.encoder.config)
        patches=self.backbone.encoder.embeddings.patch_embeddings
        expected=(self.grid['tubelet_size'],*self.grid['patch_size'])
        if patches.num_patches!=self.grid['total_tokens'] or tuple(patches.projection.kernel_size)!=expected or tuple(patches.projection.stride)!=expected:
            raise ValueError('Loaded VideoMAE patch projection differs from inferred token grid')
        for p in self.parameters():p.requires_grad_(False)
        self.eval()

    def train(self,mode=True):
        super().train(False)
        return self

    def forward(self,pixels):
        grid=self.grid
        expected=(1,grid['num_frames'],3,*grid['image_size'])
        if tuple(pixels.shape)!=expected or pixels.dtype!=torch.float32 or not torch.isfinite(pixels).all():
            raise ValueError('Expected one finite FP32 checkpoint-preprocessed clip: '+str(expected))
        device=next(self.backbone.encoder.parameters()).device.type
        with torch.inference_mode(),torch.autocast(device_type=device,dtype=torch.float16,enabled=device=='cuda'):
            tokens=self.backbone.encoder(pixel_values=pixels).last_hidden_state
        temporal=spatial_pool_tokens(tokens,grid)
        return dict(temporal_feature=temporal,same_pass_mean=tokens.float().mean(dim=1))
