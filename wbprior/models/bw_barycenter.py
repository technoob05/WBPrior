"""Bures-Wasserstein barycenter helpers (Alvarez-Esteban fixed-point).

The BW iteration on per-prototype covariances Sigma_k is integrated into
`spectral_parts.LaplacianSpectralPartDiscovery.forward` for performance
(Sigma_k and assignment are produced in the same pass). This module re-exposes
a stand-alone iteration so it can be unit-tested or reused in ablations.

For a soft assignment A in (B, K, N) with mass M_k = sum_i A_{i,k} and per-
patch covariances Sigma_n in (B, N, D), the barycenter Sigma_k satisfies the
Alvarez-Esteban fixed-point:

    Sigma_k^{(t+1)} = (sum_i A_{i,k} (Sigma_k^{(t)} Sigma_n)^{1/2})^2 / Sigma_k^{(t)}

We use diagonal Sigma's (`bary_dim` channels) so all square roots reduce to
elementwise sqrt and the iteration is closed-form.
"""
import torch


@torch.no_grad()  # called inside an explicit autocast(False) block in spectral_parts.
def bw_barycenter(assign_t: torch.Tensor, sigma_n: torch.Tensor,
                   n_iters: int = 3) -> torch.Tensor:
    """Diagonal Bures-Wasserstein barycenter.

    assign_t : (B, K, N)  -- soft assignment, transposed.
    sigma_n  : (B, N, D)  -- per-patch (diagonal) covariances, positive.
    Returns Sigma_k of shape (B, K, D), positive.
    """
    mass = assign_t.sum(-1, keepdim=True).clamp(min=1e-6)
    sigma_k = torch.bmm(assign_t, sigma_n) / mass
    for _ in range(n_iters):
        sqrt_prod = torch.sqrt(
            sigma_k.unsqueeze(2).clamp(min=1e-8)
            * sigma_n.unsqueeze(1).clamp(min=1e-8)
        )
        sigma_root = (assign_t.unsqueeze(-1) * sqrt_prod).sum(2) / mass.clamp(min=1e-6)
        sigma_k = sigma_root.pow(2) / sigma_k.clamp(min=1e-6)
    return sigma_k
