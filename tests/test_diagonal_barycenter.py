import importlib.util
import os
import unittest
from pathlib import Path

os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '0'
import torch

PATH = Path(__file__).resolve().parents[1] / 'wbprior/models/diagonal_barycenter.py'
spec = importlib.util.spec_from_file_location('diagonal_barycenter_test', PATH)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
barycenter = module.diagonal_barycenter


class DiagonalBarycenterTests(unittest.TestCase):
    def test_exact_closed_form(self):
        mu = torch.tensor([[[0., 2.], [4., 6.]]], dtype=torch.float64)
        var = torch.tensor([[[1., 4.], [9., 16.]]], dtype=torch.float64)
        weight = torch.tensor([[[1.], [3.]]], dtype=torch.float64)
        result = barycenter(mu, var, weight)
        torch.testing.assert_close(result.mean, torch.tensor([[[3., 5.]]], dtype=mu.dtype))
        torch.testing.assert_close(result.scale, torch.tensor([[[2.5, 3.5]]], dtype=mu.dtype))
        torch.testing.assert_close(result.variance, torch.tensor([[[6.25, 12.25]]], dtype=mu.dtype))

    def test_identical_distributions_and_zero_variance(self):
        mu = torch.tensor([[[3., -2.], [3., -2.], [3., -2.]]], requires_grad=True)
        var = torch.tensor([[[0., 4.], [0., 4.], [0., 4.]]], requires_grad=True)
        w = torch.tensor([[[1., 3.], [2., 0.], [4., 1.]]], requires_grad=True)
        result = barycenter(mu, var, w)
        torch.testing.assert_close(result.mean, torch.tensor([[[3., -2.], [3., -2.]]]))
        torch.testing.assert_close(result.scale, torch.tensor([[[0., 2.], [0., 2.]]]))
        (result.mean.sum() + result.scale.sum() + result.variance.sum()).backward()
        self.assertTrue(torch.isfinite(var.grad).all())
        self.assertTrue((var.grad[..., 0] == 0).all())

    def test_weight_scaling_and_patch_permutation(self):
        torch.manual_seed(42)
        mu = torch.randn(2, 5, 3)
        var = torch.rand(2, 5, 3) + 0.01
        w = torch.rand(2, 5, 4)
        original = barycenter(mu, var, w)
        scaled = barycenter(mu, var, w * torch.tensor([1., 5., 0.1, 13.]))
        perm = torch.tensor([3, 0, 4, 1, 2])
        permuted = barycenter(mu[:, perm], var[:, perm], w[:, perm])
        for a, b, c in zip(original, scaled, permuted):
            torch.testing.assert_close(a, b)
            torch.testing.assert_close(a, c)

    def test_gradcheck(self):
        torch.manual_seed(17)
        mu = torch.randn(1, 3, 2, dtype=torch.float64, requires_grad=True)
        var = (torch.rand(1, 3, 2, dtype=torch.float64) + 0.1).requires_grad_()
        w = (torch.rand(1, 3, 2, dtype=torch.float64) + 0.1).requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(barycenter, (mu, var, w)))

    def test_invalid_inputs(self):
        mu = torch.zeros(1, 2, 3)
        var = torch.ones_like(mu)
        w = torch.ones(1, 2, 2)
        invalid = [(mu[:, :, 0], var, w), (mu, var[:, :, :2], w),
                   (mu, var, torch.zeros_like(w)), (mu, -var, w),
                   (mu, var, -w), (mu, var, w.double()),
                   (mu, torch.full_like(var, float('nan')), w),
                   (mu, var, torch.full_like(w, float('inf'))),
                   (mu[:, :0], var[:, :0], w[:, :0])]
        for args in invalid:
            with self.subTest(shapes=[x.shape for x in args]), self.assertRaises(ValueError):
                barycenter(*args)
        with self.assertRaises(TypeError):
            barycenter(mu, var, None)

    @unittest.skipUnless(torch.backends.mps.is_available(), 'MPS unavailable')
    def test_mps_outputs_and_gradients_match_cpu(self):
        torch.manual_seed(12)
        inputs = [torch.randn(2, 8, 4), torch.rand(2, 8, 4) + 0.1,
                  torch.rand(2, 8, 3) + 0.1]
        results = []
        for device in ('cpu', 'mps'):
            tensors = [x.detach().to(device).clone().requires_grad_() for x in inputs]
            output = barycenter(*tensors)
            sum(t.square().sum() for t in output).backward()
            results.append(([x.detach().cpu() for x in output],
                            [x.grad.detach().cpu() for x in tensors]))
        for a, b in zip(results[0][0] + results[0][1], results[1][0] + results[1][1]):
            self.assertTrue(torch.isfinite(b).all())
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


if __name__ == '__main__':
    unittest.main()
