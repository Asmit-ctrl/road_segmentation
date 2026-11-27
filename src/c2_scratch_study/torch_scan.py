"""Portable selective scan with the exact Mamba affine recurrence.

The official VMamba implementation supplies a sequential torch reference.
Here only its execution algorithm changes: associative affine prefix scans
replace the Python loop. No learned tensors, scan routes, or SSM equations
change. Multiplication replaces division/cumprod ratios to avoid underflow
division. A custom first-order backward retains linear activation storage.
"""
import torch
from torch.nn import functional as F


def _affine_prefix(a, b):
    """h[t] = a[t]*h[t-1] + b[t], h[-1]=0; scan last axis."""
    if a.shape != b.shape or a.ndim < 1 or a.shape[-1] < 1:
        raise ValueError('Affine scan requires equal nonempty tensor shapes')
    # Hillis-Steele associative composition: (a2,b2) o (a1,b1).
    # a is in [0,1] for Mamba, so long-product underflow is benign.
    step = 1
    while step < a.shape[-1]:
        b = torch.cat((b[..., :step], b[..., step:] + a[..., step:] * b[..., :-step]), dim=-1)
        a = torch.cat((a[..., :step], a[..., step:] * a[..., :-step]), dim=-1)
        step *= 2
    return b


class _AffineScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        h = _affine_prefix(a, b)
        ctx.save_for_backward(a, h)
        return h

    @staticmethod
    def backward(ctx, grad_h):
        a, h = ctx.saved_tensors
        # Adjoint: g[t] = grad_h[t] + a[t+1]*g[t+1].
        following_a = torch.cat((a[..., 1:], torch.zeros_like(a[..., :1])), dim=-1)
        g = _affine_prefix(following_a.flip(-1), grad_h.flip(-1)).flip(-1)
        previous_h = torch.cat((torch.zeros_like(h[..., :1]), h[..., :-1]), dim=-1)
        return g * previous_h, g


def affine_scan(a, b):
    """Differentiable affine prefix scan (first-order gradients supported)."""
    return _AffineScan.apply(a, b)


def selective_scan_parallel_torch(u, delta, A, B, C, D=None, delta_bias=None,
                                  delta_softplus=True, oflex=True, *args, **kwargs):
    """Drop-in signature for official VMamba selective_scan_torch.

    u/delta: [batch, groups*channels, length]; A: [groups*channels,state].
    B/C: [batch,groups,state,length]. All SSM arithmetic is FP32, matching
    the official torch implementation; FP64 is retained for numerical tests.
    """
    if u.ndim != 3 or delta.shape != u.shape or B.ndim != 4 or C.shape != B.shape:
        raise ValueError('Invalid selective-scan tensor dimensions')
    batch, total_channels, length = u.shape
    b_batch, groups, state, b_length = B.shape
    if (b_batch != batch or b_length != length or total_channels % groups
            or A.shape != (total_channels, state)):
        raise ValueError('Inconsistent selective-scan batch/group/state/length')
    dtype_in = u.dtype
    compute_dtype = torch.float64 if u.dtype == torch.float64 else torch.float32
    channels = total_channels // groups
    u, delta, A, B, C = [t.to(compute_dtype) for t in (u, delta, A, B, C)]
    if delta_bias is not None:
        delta = delta + delta_bias.to(compute_dtype).view(1, total_channels, 1)
    if delta_softplus:
        delta = F.softplus(delta)
    grouped_delta = delta.reshape(batch, groups, channels, 1, length)
    grouped_u = u.reshape(batch, groups, channels, 1, length)
    a = torch.exp(grouped_delta * A.reshape(1, groups, channels, state, 1))
    b = grouped_delta * B.unsqueeze(2) * grouped_u
    hidden = affine_scan(a, b)
    out = (hidden * C.unsqueeze(2)).sum(3).reshape(batch, total_channels, length)
    if D is not None:
        out = out + u * D.to(compute_dtype).view(1, total_channels, 1)
    return out if oflex else out.to(dtype_in)
