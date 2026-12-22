"""Laplacian Spectral Part Discovery + Bures-Wasserstein barycenter substrate.

Soft assignment A_{i,k} is read off the top-K non-trivial eigenvectors of the
normalised Laplacian L = I - D^{-1/2} W D^{-1/2} of a kNN cosine-affinity graph
over patch tokens. `eigh` runs in float32 at a downsampled grid
(`SPECTRAL_DOWNSAMPLE`), then U is bilinearly upsampled to the full grid for
assignment. Per-prototype representations come from a Bures-Wasserstein
fixed-point iteration on per-prototype covariance Sigma_k (Alvarez-Esteban).

Prototypes are NOT learnable -- the substrate is the BW barycenter of the
spectrally-grouped patches, computed on-the-fly per minibatch.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import CFG
from .film import ConditionalAltitudeFiLM


class LaplacianSpectralPartDiscovery(nn.Module):
    def __init__(self, feat_dim: int = 384, n_parts: int = 8, part_dim: int = 256,
                 temperature: float = 0.07, num_altitudes: int = 4, cfg=CFG):
        super().__init__()
        self.cfg = cfg
        self.n_parts = n_parts
        self.temperature = temperature
        self.feat_proj = nn.Sequential(
            nn.Linear(feat_dim, part_dim), nn.LayerNorm(part_dim), nn.GELU()
        )
        self.altitude_film = ConditionalAltitudeFiLM(feat_dim, part_dim, num_altitudes)

        self.bary_dim = cfg.BARY_STALK_DIM
        self.bw_iters = cfg.BARY_FIXED_PT_ITERS
        self.eps = cfg.SINKHORN_EPS
        self.sinkhorn_iters = cfg.SINKHORN_ITERS
        self.assign_temp = cfg.ASSIGN_TEMP
        self.knn_k = cfg.SPECTRAL_KNN
        self.ds_factor = cfg.SPECTRAL_DOWNSAMPLE

        self.assignment_mode = getattr(cfg, 'ASSIGNMENT', 'spectral')
        if self.assignment_mode not in ('spectral', 'prototype'):
            raise ValueError(
                f"Unknown ASSIGNMENT={self.assignment_mode!r}; expected spectral or prototype"
            )
        if self.assignment_mode == 'prototype':
            self.prototypes = nn.Parameter(torch.randn(n_parts, part_dim) * 0.02)

        self.to_bary = nn.Linear(part_dim, self.bary_dim)
        self.cov_head = nn.Sequential(nn.Linear(part_dim, self.bary_dim), nn.Softplus())
        self.from_bary = nn.Linear(self.bary_dim, part_dim)
        self.refine = nn.Sequential(
            nn.LayerNorm(part_dim), nn.Linear(part_dim, part_dim * 2),
            nn.GELU(), nn.Linear(part_dim * 2, part_dim),
        )
        self.salience_head = nn.Sequential(
            nn.Linear(part_dim, 64), nn.GELU(), nn.Linear(64, 1), nn.Sigmoid()
        )
        self.part_gate = nn.Sequential(
            nn.Linear(part_dim, part_dim // 4), nn.GELU(),
            nn.Linear(part_dim // 4, 1),
        )
        nn.init.constant_(self.part_gate[-1].bias, 2.0)

    @staticmethod
    def _binary_concrete(logits, tau: float = 0.5, hard: bool = False):
        """Sample the Logistic-sigmoid relaxation of a Bernoulli gate.

        Binary Concrete uses Logistic noise, which is the difference of two
        i.i.d. Gumbels.  A single Gumbel is asymmetric and shifts the gate
        probability, so it is not an equivalent replacement.
        """
        u = torch.rand_like(logits).clamp_(min=1e-6, max=1.0 - 1e-6)
        logistic_noise = torch.log(u) - torch.log1p(-u)
        y_soft = torch.sigmoid((logits + logistic_noise) / tau)
        if hard:
            y_hard = (y_soft > 0.5).float()
            return y_hard - y_soft.detach() + y_soft
        return y_soft

    def _spectral_assignment(self, feat, tokens, H, W):
        """Top-K Laplacian eigenvectors at a downsampled patch grid.

        Returns (A_full, U_ds, feat_ds, A_ds, tokens_ds):
            A_full:  (B, H*W, K)   soft assignment at full patch resolution
            U_ds:    (B, Hd*Wd, K) eigenvectors at downsampled resolution
            feat_ds: (B, Hd*Wd, D) downsampled features (for fmap descriptors)
            A_ds:    (B, Hd*Wd, K) soft assignment at downsampled resolution
        """
        B, _, D = feat.shape
        K = self.n_parts
        ds = max(self.ds_factor, 1)
        Hd = max(H // ds, 1)
        Wd = max(W // ds, 1)
        Nd = Hd * Wd

        feat_2d = feat.transpose(1, 2).reshape(B, D, H, W)
        feat_ds_2d = F.adaptive_avg_pool2d(feat_2d, output_size=(Hd, Wd))
        feat_ds = feat_ds_2d.reshape(B, D, Nd).transpose(1, 2).contiguous()

        T = tokens.shape[-1]
        tokens_ds = F.adaptive_avg_pool2d(
            tokens.transpose(1, 2).reshape(B, T, H, W), output_size=(Hd, Wd)
        ).reshape(B, T, Nd).transpose(1, 2).contiguous()

        if self.assignment_mode == 'prototype':
            protos = F.normalize(self.prototypes.float(), dim=-1)
            A_full = F.softmax(
                torch.matmul(F.normalize(feat.float(), dim=-1), protos.t()) / self.assign_temp,
                dim=-1)
            A_ds = F.softmax(
                torch.matmul(F.normalize(feat_ds.float(), dim=-1), protos.t()) / self.assign_temp,
                dim=-1)
            return A_full, A_ds, feat_ds, A_ds, tokens_ds

        with torch.amp.autocast('cuda', enabled=False):
            f32 = F.normalize(tokens_ds.float(), dim=-1)
            sim = torch.bmm(f32, f32.transpose(1, 2))
            kk = min(self.knn_k + 1, Nd)
            top_vals, top_idx = sim.topk(kk, dim=-1)
            W_aff = torch.zeros_like(sim)
            W_aff.scatter_(2, top_idx, top_vals.clamp(min=0.0))
            W_aff = 0.5 * (W_aff + W_aff.transpose(1, 2))
            W_aff = W_aff - torch.diag_embed(torch.diagonal(W_aff, dim1=1, dim2=2))
            deg = W_aff.sum(-1).clamp(min=1e-6)
            d_inv_sqrt = deg.pow(-0.5)
            L = (torch.eye(Nd, device=feat.device).unsqueeze(0).expand(B, -1, -1)
                 - W_aff * d_inv_sqrt.unsqueeze(-1) * d_inv_sqrt.unsqueeze(-2))
            L = 0.5 * (L + L.transpose(1, 2))
            eig_input = L.to('cpu') if L.device.type == 'mps' else L
            try:
                eigvals, eigvecs = torch.linalg.eigh(eig_input)
            except Exception:
                eigvals, eigvecs = torch.linalg.eigh(
                    eig_input + 1e-4 * torch.eye(Nd, device=eig_input.device).unsqueeze(0)
                )
            if L.device.type == 'mps':
                eigvals, eigvecs = eigvals.to(L.device), eigvecs.to(L.device)
            U_ds = eigvecs[:, :, 1:K + 1].contiguous()  # drop trivial lambda_0

        U_ds_2d = U_ds.transpose(1, 2).reshape(B, K, Hd, Wd)
        U_full_2d = F.interpolate(U_ds_2d, size=(H, W), mode='bilinear', align_corners=False)
        U_full = U_full_2d.reshape(B, K, H * W).transpose(1, 2).contiguous()
        A_full = F.softmax(U_full.abs() / self.assign_temp, dim=-1)
        A_ds = F.softmax(U_ds.abs() / self.assign_temp, dim=-1)
        return A_full, U_ds, feat_ds, A_ds, tokens_ds

    def forward(self, patch_features, spatial_hw, cls_token=None):
        B, N, _ = patch_features.shape
        H, W = spatial_hw
        K = self.n_parts

        feat = self.feat_proj(patch_features)
        feat, alt_logits = self.altitude_film(feat, cls_token)

        assign, U_ds, feat_ds, assign_ds, tokens_ds = self._spectral_assignment(
            feat, patch_features, H, W)
        assign_t = assign.transpose(1, 2)  # (B, K, N)
        mass = assign_t.sum(-1, keepdim=True).clamp(min=1e-6)

        x_bary = self.to_bary(feat)
        sigma_n = self.cov_head(feat).clamp(min=1e-3, max=10.0)
        mu_k = torch.bmm(assign_t, x_bary) / mass

        # Bures-Wasserstein fixed-point on Sigma_k (Alvarez-Esteban).  Every
        # arm runs the same computation and the same residual loss; the arms
        # differ only in which part variance reaches the readout: `bw` the
        # barycenter, `mean_std` the arithmetic mean of patch variances, and
        # `mean` none (zero spread).
        with torch.amp.autocast('cuda', enabled=False):
            sigma_n32 = sigma_n.float()
            assign_t32 = assign_t.float()
            mass32 = mass.float()
            sigma_arith = (torch.bmm(assign_t32, sigma_n32) / mass32)
            sigma_k = sigma_arith
            residual = torch.zeros((), device=feat.device)
            aggregation = getattr(self.cfg, 'AGGREGATION', 'bw')
            if aggregation not in ('bw', 'mean_std', 'mean'):
                raise ValueError(
                    f"Unknown AGGREGATION={aggregation!r}; expected bw, mean_std, or mean"
                )
            for _ in range(self.bw_iters):
                sqrt_prod = torch.sqrt(
                    sigma_k.unsqueeze(2).clamp(min=1e-8)
                    * sigma_n32.unsqueeze(1).clamp(min=1e-8)
                )
                sigma_root = (assign_t32.unsqueeze(-1) * sqrt_prod).sum(2) / mass32.clamp(min=1e-6)
                sigma_new = sigma_root.pow(2) / sigma_k.clamp(min=1e-6)
                residual = residual + (sigma_new - sigma_k).abs().mean()
                sigma_k = sigma_new
            if aggregation == 'mean_std':
                sigma_k = sigma_arith
            elif aggregation == 'mean':
                sigma_k = torch.zeros_like(sigma_arith)
            l_eigengap = residual / max(self.bw_iters, 1)
            # Placeholder for cross-view Sinkhorn (computed in WBPLoss).
            l_rayleigh = feat.new_zeros(())
            # Coverage entropy of the mass distribution -> orthogonality proxy.
            m_n = mass.float().squeeze(-1)
            m_n = m_n / m_n.sum(-1, keepdim=True).clamp(min=1e-6)
            ent = -(m_n * m_n.clamp(min=1e-8).log()).sum(-1).mean()
            l_orth = (math.log(K) - ent).clamp(min=0.0)

        scale_k = sigma_k.sqrt() if aggregation != 'mean' else sigma_k
        cov_inj = self.from_bary(scale_k.to(feat.dtype))
        mu_inj = self.from_bary(mu_k)
        part_feat = mu_inj + 0.1 * cov_inj
        part_feat = part_feat + self.refine(part_feat)

        gate_logits = self.part_gate(part_feat).squeeze(-1)
        if self.training:
            gate = self._binary_concrete(gate_logits, tau=0.5, hard=True)
        else:
            gate = (torch.sigmoid(gate_logits) > 0.5).float()
        active_count = gate.sum(dim=1)
        for b_idx in range(B if self.training else 0):
            if active_count[b_idx] < 4:
                _, topk = torch.sigmoid(gate_logits[b_idx]).topk(4)
                gate[b_idx] = 0.0
                gate[b_idx, topk] = 1.0
        part_feat = part_feat * gate.unsqueeze(-1)

        device = feat.device
        gy = torch.arange(H, device=device).float() / max(H - 1, 1)
        gx = torch.arange(W, device=device).float() / max(W - 1, 1)
        grid_y, grid_x = torch.meshgrid(gy, gx, indexing='ij')
        coords = torch.stack([grid_x.flatten(), grid_y.flatten()], dim=-1)
        part_pos = torch.bmm(assign_t, coords.unsqueeze(0).expand(B, -1, -1)) / mass

        salience = self.salience_head(part_feat).squeeze(-1)
        gate_sparsity = torch.sigmoid(gate_logits).mean()

        return {
            'part_features': part_feat, 'part_positions': part_pos,
            'assignment': assign, 'salience': salience,
            'projected_patches': feat, 'gate_sparsity': gate_sparsity,
            'gate': gate, 'alt_logits': alt_logits,
            'U_ds': U_ds, 'feat_ds': feat_ds, 'tokens_ds': tokens_ds,
            'part_mean': mu_k, 'part_scale': scale_k, 'assignment_ds': assign_ds,
            'l_rayleigh': l_rayleigh, 'l_orth': l_orth, 'l_eigengap': l_eigengap,
        }
