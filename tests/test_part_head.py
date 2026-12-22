import torch

from wbprior.config import CFG
from wbprior.models.spectral_parts import LaplacianSpectralPartDiscovery


def _head():
    torch.manual_seed(0)
    return LaplacianSpectralPartDiscovery(384, CFG.N_PARTS, CFG.PART_DIM, cfg=CFG)


def test_part_moments_match_the_closed_form():
    head = _head().eval()
    x, cls = torch.randn(2, 1024, 384), torch.randn(2, 384)
    with torch.no_grad():
        out = head(x, (32, 32), cls_token=cls)
        z = out['projected_patches']
        w = out['assignment'] / out['assignment'].sum(1, keepdim=True)
        s = head.cov_head(z).clamp(1e-3, 10.0).sqrt()
        mean = torch.einsum('bnk,bnd->bkd', w, head.to_bary(z))
        scale = torch.einsum('bnk,bnd->bkd', w, s)
    assert out['part_scale'].shape == (2, 12, 32)
    assert torch.allclose(out['part_mean'], mean, atol=1e-5)
    assert torch.allclose(out['part_scale'], scale, atol=1e-4)


def test_assignment_ignores_token_rotation():
    head = _head().eval()
    x, cls = torch.randn(1, 1024, 384), torch.randn(1, 384)
    q, _ = torch.linalg.qr(torch.randn(384, 384, dtype=torch.float64))
    z = head.feat_proj(x)
    with torch.no_grad():
        a = head._spectral_assignment(z, x.double(), 32, 32)[0]
        b = head._spectral_assignment(z, x.double() @ q.T, 32, 32)[0]
    assert torch.allclose(a, b, atol=1e-2)


def test_minimum_part_floor_is_training_only():
    head = _head()
    torch.nn.init.constant_(head.part_gate[-1].bias, -50.0)
    x, cls = torch.randn(1, 1024, 384), torch.randn(1, 384)
    assert head.train()(x, (32, 32), cls_token=cls)['gate'].sum() == 4
    assert head.eval()(x, (32, 32), cls_token=cls)['gate'].sum() == 0


def test_scale_receives_gradient():
    head = _head().train()
    out = head(torch.randn(1, 1024, 384), (32, 32), cls_token=torch.randn(1, 384))
    out['part_scale'].sum().backward()
    assert head.cov_head[0].weight.grad.abs().sum() > 0
