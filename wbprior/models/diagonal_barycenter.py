"""Closed-form 2-Wasserstein barycenter of diagonal Gaussian patches."""
from typing import NamedTuple

import torch


class DiagonalBarycenter(NamedTuple):
    mean: torch.Tensor
    scale: torch.Tensor
    variance: torch.Tensor


def diagonal_barycenter(means: torch.Tensor, variances: torch.Tensor,
                        assignments: torch.Tensor) -> DiagonalBarycenter:
    """Aggregate [B,N,D] patch Gaussians with [B,N,K] nonnegative weights.

    The returned tensors have shape [B,K,D]. Weights are normalized over the
    N patches for each part; every part must have strictly positive mass.
    Variances may be zero to represent a point mass. The derivative of sqrt at
    zero is undefined; this function uses a zero derivative at that boundary.
    """
    tensors = (means, variances, assignments)
    if not all(isinstance(x, torch.Tensor) for x in tensors):
        raise TypeError('means, variances and assignments must be tensors')
    if means.ndim != 3 or variances.ndim != 3 or assignments.ndim != 3:
        raise ValueError('means, variances and assignments must be rank 3')
    if means.shape != variances.shape or assignments.shape[:2] != means.shape[:2]:
        raise ValueError('expected means/variances [B,N,D] and assignments [B,N,K]')
    if any(size == 0 for size in means.shape) or assignments.shape[2] == 0:
        raise ValueError('batch, patch, feature and part dimensions must be nonzero')
    if not means.is_floating_point() or any(x.dtype != means.dtype for x in tensors):
        raise ValueError('inputs must share a floating-point dtype')
    if any(x.device != means.device for x in tensors):
        raise ValueError('inputs must be on the same device')
    if not all(torch.isfinite(x).all().item() for x in tensors):
        raise ValueError('inputs must contain only finite values')
    if (variances < 0).any().item() or (assignments < 0).any().item():
        raise ValueError('variances and assignments must be nonnegative')
    mass = assignments.sum(dim=1, keepdim=True)
    if not torch.isfinite(mass).all().item() or (mass <= 0).any().item():
        raise ValueError('each part must have finite, strictly positive assignment mass')
    weights_t = (assignments / mass).transpose(1, 2)
    positive = variances > 0
    scales = torch.where(positive, variances, torch.ones_like(variances)).sqrt()
    scales = torch.where(positive, scales, torch.zeros_like(scales))
    mean = torch.bmm(weights_t, means)
    scale = torch.bmm(weights_t, scales)
    variance = scale.square()
    if not all(torch.isfinite(x).all().item() for x in (mean, scale, variance)):
        raise ValueError('barycenter overflowed')
    return DiagonalBarycenter(mean, scale, variance)
