"""Freshly initialized VMamba U-Net and DeepGlobe training losses."""
from copy import deepcopy
from functools import partial
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from .vmamba_adapter import _load_official_module
from .torch_scan import selective_scan_parallel_torch

SIZE = 256
WIDTHS = (48, 96, 192, 384)


class MambaUNet(nn.Module):
    def __init__(self):
        super().__init__()
        vmamba = _load_official_module()
        vmamba.selective_scan_torch = selective_scan_parallel_torch
        self.encoder = vmamba.VSSM(
            depths=(1, 2, 4, 1), dims=list(WIDTHS), patch_size=4, in_chans=3,
            ssm_d_state=1, ssm_ratio=1., ssm_init='v0', forward_type='v05_noz',
            ssm_conv_bias=False, mlp_ratio=3., drop_path_rate=.1, norm_layer='ln2d',
            downsample_version='v3', patchembed_version='v2', use_checkpoint=False,
        )
        del self.encoder.classifier
        for layer in self.encoder.layers:
            for block in layer.blocks:
                block.op.forward_core = partial(
                    block.op.forward_corev2, force_fp32=False, no_einsum=True,
                    selective_scan_backend='torch', scan_force_torch=True,
                )
        self.projects = nn.ModuleList(nn.Conv2d(WIDTHS[i]+WIDTHS[i+1], WIDTHS[i], 1)
                                      for i in (2, 1, 0))
        self.decoder = nn.ModuleList(deepcopy(self.encoder.layers[i].blocks[0]) for i in (2, 1, 0))
        self.road = nn.Conv2d(WIDTHS[0], 1, 1)
        self.junction = nn.Sequential(nn.Conv2d(WIDTHS[0], 32, 1), nn.GELU(), nn.Conv2d(32, 1, 1))

    def forward(self, rgb, *, graph_features=False):
        x = self.encoder.patch_embed(rgb * 2 - 1)
        skips = []
        for layer in self.encoder.layers:
            x = layer.blocks(x)
            skips.append(x)
            x = layer.downsample(x)
        decoded = []
        for project, block, skip in zip(self.projects, self.decoder, skips[-2::-1]):
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            x = block(project(torch.cat((x, skip), dim=1)))
            decoded.append(x)
        road = F.interpolate(self.road(x), size=rgb.shape[-2:], mode='bilinear', align_corners=False)
        if graph_features:
            return road, self.junction(x), list(reversed(decoded))
        return road, self.junction(x)


def junction_target(mask):
    sk = skeletonize(mask)
    p = np.pad(sk, 1)
    n = mask.shape[0]
    offsets = [(0,0),(0,1),(0,2),(1,2),(2,2),(2,1),(2,0),(1,0)]
    ring = [p[y:y+n,x:x+n] for y,x in offsets]
    branches = sum((current & ~previous).astype(np.uint8)
                   for current,previous in zip(ring, ring[-1:]+ring[:-1]))
    junctions = ndi.binary_dilation(sk & (branches >= 3), iterations=2)
    return junctions.reshape(n//4,4,n//4,4).any(axis=(1,3))


def training_loss(road_logits, junction_logits, mask, junction):
    road_logits = road_logits.float()
    probability = road_logits.sigmoid()
    dims = (1,2,3)
    dice = (2*(probability*mask).sum(dims)+1)/(probability.sum(dims)+mask.sum(dims)+1)
    road_loss = .5*F.binary_cross_entropy_with_logits(road_logits, mask) + .5*(1-dice.mean())
    junction_loss = F.binary_cross_entropy_with_logits(junction_logits.float(), junction,
                                                       pos_weight=junction.new_tensor(8.))
    return road_loss + .10*junction_loss
