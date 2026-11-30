"""Separate frozen adapter retaining eight tubelets and four exact spatial cells."""
import torch
from torch import nn
from temporal_videomae import TemporalVideoMAE,infer_token_grid

EXPECTED_GRID=infer_token_grid(dict(num_frames=16,tubelet_size=2,image_size=224,patch_size=16,hidden_size=384))


def validate_geometry(grid):
    if grid!=EXPECTED_GRID:raise ValueError('Requires exact verified16/2/8/224/16/14x14/384/1568 T,H,W,D geometry')
    return grid


def reshape_tokens(tokens,grid):
    validate_geometry(grid)
    if tokens.ndim!=3 or tuple(tokens.shape[1:])!=(1568,384) or not tokens.is_floating_point():
        raise ValueError('Expected floating encoder tokens [B,1568,384]; no CLS/masked-token fallback')
    if not torch.isfinite(tokens).all():raise ValueError('Non-finite encoder tokens')
    return tokens.float().reshape(len(tokens),8,14,14,384)


def quadrant_pool_tokens(tokens,grid):
    shaped=reshape_tokens(tokens,grid)
    # T,H,W,D order: split H into2x7, W into2x7, average ONLY the
    # two within-quadrant axes. Preserve T and the2x2 grid in storage.
    return shaped.reshape(len(tokens),8,2,7,2,7,384).mean(dim=(3,5))


class SpatiotemporalVideoMAE(nn.Module):
    def __init__(self,directory):
        super().__init__()
        self.base=TemporalVideoMAE(directory)
        self.grid=validate_geometry(self.base.grid)
        for parameter in self.parameters():parameter.requires_grad_(False)
        self.eval()

    @property
    def backbone(self):return self.base.backbone

    def train(self,mode=True):
        super().train(False)
        return self

    def forward(self,pixels):
        if tuple(pixels.shape)!=(1,16,3,224,224) or pixels.dtype!=torch.float32 or not torch.isfinite(pixels).all():
            raise ValueError('Expected one finite FP32 preprocessed [1,16,3,224,224] clip')
        device=next(self.backbone.encoder.parameters()).device.type
        with torch.inference_mode(),torch.autocast(device_type=device,dtype=torch.float16,enabled=device=='cuda'):
            tokens=self.backbone.encoder(pixel_values=pixels).last_hidden_state
        return quadrant_pool_tokens(tokens,self.grid)
