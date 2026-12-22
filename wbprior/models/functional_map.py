"""Functional Map cross-view alignment (Ovsjanikov SIGGRAPH 2012).

Given drone & satellite Laplacian eigenbases U_d, U_s in (B, N, K) and
projected patch features X_d, X_s in (B, N, D), compute:

    C    = U_d^T @ U_s            -- the functional map matrix (K x K)
    F_d  = U_d^T @ X_d            -- spectral descriptors of drone
    F_s_ = U_s^T @ X_s            -- spectral descriptors of satellite

The two losses (paper):
    descriptor transfer:  || C @ F_d - F_s_ ||^2
    map bijectivity:      || C @ C^T - I_K ||^2

Used inside `WBPLoss` as part of the Alignment group.
"""
import torch


def functional_map(U_d: torch.Tensor, U_s: torch.Tensor):
    """Returns C of shape (B, K, K)."""
    return torch.bmm(U_d.transpose(1, 2), U_s)


def spectral_descriptors(U: torch.Tensor, X: torch.Tensor):
    """Project features X onto the eigenbasis U: F = U^T @ X (shape B, K, D)."""
    return torch.bmm(U.transpose(1, 2), X)


def fmap_losses(U_d: torch.Tensor, U_s: torch.Tensor,
                X_d: torch.Tensor, X_s: torch.Tensor):
    """Returns (l_desc, l_orth, C). All in float32."""
    C = functional_map(U_d, U_s)
    F_d = spectral_descriptors(U_d, X_d)
    F_s = spectral_descriptors(U_s, X_s)
    l_desc = (torch.bmm(C, F_d) - F_s).pow(2).mean()
    K = C.shape[1]
    I_K = torch.eye(K, device=C.device).unsqueeze(0)
    l_orth = (torch.bmm(C, C.transpose(1, 2)) - I_K).pow(2).sum(dim=(1, 2)).mean()
    return l_desc, l_orth, C
