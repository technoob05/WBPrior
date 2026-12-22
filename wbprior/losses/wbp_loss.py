"""WBPLoss: 4-group Kendall uncertainty-weighted multi-task loss for WBPrior.

Groups: alignment / distillation / part / altitude.
Adds two pieces SkyPart did not have:
- Functional-map cross-view alignment (descriptor transfer + bijectivity, paper).
- Per-prototype debiased Sinkhorn divergence S_eps(nu_k^d, nu_k^s) on the
  downsampled patch grid (paper Eq. 4), replacing SkyPart's per-image patch
  -> prototype Sinkhorn.

Reverse KL UAPA + Kendall scalarization match SkyPart so the alignment-side
ablation deltas remain directly comparable across the two papers.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import CFG
from .components import (
    SupInfoNCELoss, CircleLoss, ProxyAnchorLoss, UAPALoss,
    CrossDistillationLoss, EMADistillationLoss, VICRegLoss, PatchNCELoss,
)


def _sinkhorn_value(K_mat, C, a, b, n_iters: int):
    """One Sinkhorn run with kernel K_mat = exp(-C/eps) and marginals a, b
    (each summing to 1 along last dim). Returns transport cost <T, C> as (B,)."""
    u = torch.ones_like(a)
    for _ in range(n_iters):
        v = b / (torch.bmm(K_mat.transpose(1, 2), u.unsqueeze(-1)).squeeze(-1) + 1e-8)
        u = a / (torch.bmm(K_mat, v.unsqueeze(-1)).squeeze(-1) + 1e-8)
    T = u.unsqueeze(-1) * K_mat * v.unsqueeze(-2)
    return (T * C).sum(dim=(-2, -1))


def cross_view_sinkhorn(z_d, z_s, A_d, A_s, eps: float, n_iters: int):
    """Per-prototype debiased Sinkhorn divergence between drone & satellite
    patch distributions (paper Eq. 4):

        S_eps(nu_k^d, nu_k^s) = OT_eps(nu_k^d, nu_k^s)
                              - 1/2 (OT_eps(nu_k^d, nu_k^d)
                                    + OT_eps(nu_k^s, nu_k^s)),

    averaged over the K active prototypes and the batch.
    """
    B, N, _ = z_d.shape
    K = A_d.shape[-1]
    z_d_n = F.normalize(z_d, dim=-1)
    z_s_n = F.normalize(z_s, dim=-1)
    cost_ds = (1.0 - torch.bmm(z_d_n, z_s_n.transpose(1, 2))).clamp(min=0.0)
    cost_dd = (1.0 - torch.bmm(z_d_n, z_d_n.transpose(1, 2))).clamp(min=0.0)
    cost_ss = (1.0 - torch.bmm(z_s_n, z_s_n.transpose(1, 2))).clamp(min=0.0)
    Kds = torch.exp(-cost_ds / eps)
    Kdd = torch.exp(-cost_dd / eps)
    Kss = torch.exp(-cost_ss / eps)
    total = z_d.new_zeros(())
    active = 0
    for k in range(K):
        a = A_d[:, :, k]
        b = A_s[:, :, k]
        mass_d = a.sum(-1, keepdim=True)
        mass_s = b.sum(-1, keepdim=True)
        if mass_d.min().item() < 1e-3 or mass_s.min().item() < 1e-3:
            continue
        a = a / mass_d.clamp(min=1e-6)
        b = b / mass_s.clamp(min=1e-6)
        ot_ds = _sinkhorn_value(Kds, cost_ds, a, b, n_iters)
        ot_dd = _sinkhorn_value(Kdd, cost_dd, a, a, n_iters)
        ot_ss = _sinkhorn_value(Kss, cost_ss, b, b, n_iters)
        s_eps = (ot_ds - 0.5 * (ot_dd + ot_ss)).clamp(min=0.0).mean()
        total = total + s_eps
        active += 1
    return total / max(active, 1)


class WBPLoss(nn.Module):
    """Multi-task WBPrior loss with Kendall uncertainty weighting.

    Total = sum_g [exp(-s_g) * L_g + s_g] for g in {align, distill, part, alt}.
    """

    def __init__(self, num_classes: int, embed_dim: int, num_groups: int = 4, cfg=CFG):
        super().__init__()
        self.cfg = cfg
        self.log_vars = nn.Parameter(torch.zeros(num_groups))
        self.infonce = SupInfoNCELoss(temp=0.05)
        self.ce = nn.CrossEntropyLoss(label_smoothing=0.1)
        self.proxy_anchor = ProxyAnchorLoss(num_classes, embed_dim,
                                             margin=cfg.PROXY_MARGIN, alpha=cfg.PROXY_ALPHA)
        self.circle = CircleLoss(margin=cfg.CIRCLE_MARGIN, gamma=cfg.CIRCLE_GAMMA)
        self.uapa = UAPALoss(base_temperature=cfg.DISTILL_TEMP)
        self.cross_dist = CrossDistillationLoss()
        self.ema_dist = EMADistillationLoss()
        self.vicreg = VICRegLoss(cfg.VICREG_SIM_COEFF, cfg.VICREG_STD_COEFF, cfg.VICREG_COV_COEFF)
        self.patch_nce = PatchNCELoss(n_samples=cfg.PATCH_NCE_SAMPLES)
        self.recon_warmup = cfg.RECON_WARMUP

    def forward(self, d_out, s_out, labels, model, teacher, ema,
                drone, sat, alt_idx, alt_norm, epoch, device):
        cfg = self.cfg
        loss_dict = {}

        # ---- Alignment ----
        l_ce = (self.ce(d_out['logits'], labels) + self.ce(s_out['logits'], labels))
        l_ce += 0.3 * (self.ce(d_out['cls_logits'], labels)
                        + self.ce(s_out['cls_logits'], labels))
        l_nce = self.infonce(d_out['embedding'], s_out['embedding'], labels)
        l_proxy = 0.5 * (self.proxy_anchor(d_out['embedding'], labels)
                          + self.proxy_anchor(s_out['embedding'], labels))
        all_emb = torch.cat([d_out['embedding'], s_out['embedding']], dim=0)
        all_lbl = torch.cat([labels, labels], dim=0)
        l_circle = self.circle(all_emb, all_lbl)
        l_uapa = getattr(cfg, 'UAPA_WEIGHT', 1.0) * self.uapa(d_out['logits'], s_out['logits'])
        l_pnce = cfg.PATCH_NCE_WEIGHT * self.patch_nce(
            d_out['parts']['projected_patches'], s_out['parts']['projected_patches'])
        l_vicreg = cfg.VICREG_WEIGHT * self.vicreg(d_out['embedding'], s_out['embedding'])

        # Functional Map (Ovsjanikov 2012): C = U_d^T U_s, descriptor transfer + orth.
        with torch.amp.autocast('cuda', enabled=False):
            U_d = d_out['parts']['U_ds'].float()
            U_s = s_out['parts']['U_ds'].float()
            X_d = d_out['parts']['tokens_ds'].float()
            X_s = s_out['parts']['tokens_ds'].float()
            C = torch.bmm(U_d.transpose(1, 2), U_s)
            F_d = torch.bmm(U_d.transpose(1, 2), X_d)
            F_s_ = torch.bmm(U_s.transpose(1, 2), X_s)
            l_fmap_desc = cfg.FMAP_DESC_WEIGHT * (torch.bmm(C, F_d) - F_s_).pow(2).mean()
            I_K = torch.eye(C.shape[1], device=C.device).unsqueeze(0)
            l_fmap_orth = cfg.FMAP_ORTH_WEIGHT * (
                torch.bmm(C, C.transpose(1, 2)) - I_K
            ).pow(2).sum(dim=(1, 2)).mean()

        L_align = l_ce + l_nce + l_proxy + l_uapa + l_circle + l_pnce + l_vicreg + l_fmap_desc + l_fmap_orth
        loss_dict.update(l_fmap_desc=float(l_fmap_desc.item()),
                          l_fmap_orth=float(l_fmap_orth.item()))

        # ---- Distillation ----
        if teacher is not None:
            with torch.no_grad():
                t_drone = teacher(drone); t_sat = teacher(sat)
            l_cross = (self.cross_dist(d_out['projected_feat'], t_drone)
                       + self.cross_dist(s_out['projected_feat'], t_sat))
        else:
            l_cross = torch.tensor(0.0, device=device)
        with torch.no_grad():
            ema_d = ema.forward(drone, alt_idx=alt_idx)
            ema_s = ema.forward(sat, alt_idx=None)
        l_ema = 0.5 * (self.ema_dist(d_out['embedding'], ema_d)
                        + self.ema_dist(s_out['embedding'], ema_s))
        L_distill = l_cross + l_ema

        # ---- Part quality ----
        if epoch >= self.recon_warmup:
            l_recon = 0.5 * (
                model.mask_recon(d_out['parts']['projected_patches'],
                                  d_out['parts']['part_features'],
                                  d_out['parts']['assignment'])
                + model.mask_recon(s_out['parts']['projected_patches'],
                                    s_out['parts']['part_features'],
                                    s_out['parts']['assignment'])
            )
        else:
            l_recon = torch.tensor(0.0, device=device)
        l_sparse = cfg.GATE_SPARSITY * (
            d_out['parts'].get('gate_sparsity', 0) + s_out['parts'].get('gate_sparsity', 0)
        )
        # Cross-view per-prototype debiased Sinkhorn (paper Eq. 4).
        with torch.amp.autocast('cuda', enabled=False):
            z_d_xv = d_out['parts']['feat_ds'].float()
            z_s_xv = s_out['parts']['feat_ds'].float()
            A_d_xv = d_out['parts']['assignment_ds'].float()
            A_s_xv = s_out['parts']['assignment_ds'].float()
            l_sink_xv = cross_view_sinkhorn(z_d_xv, z_s_xv, A_d_xv, A_s_xv,
                                              cfg.SINKHORN_EPS, cfg.SINKHORN_ITERS)
        l_rayleigh = cfg.RAYLEIGH_WEIGHT * l_sink_xv
        l_orth = cfg.ORTH_WEIGHT * 0.5 * (
            d_out['parts']['l_orth'] + s_out['parts']['l_orth']
        )
        l_eigengap = cfg.EIGENGAP_WEIGHT * 0.5 * (
            d_out['parts']['l_eigengap'] + s_out['parts']['l_eigengap']
        )
        # Cross-view 2-Wasserstein distance between paired part prototypes.
        l_bw = getattr(cfg, 'BW_WEIGHT', 1.0) * (
            (d_out['parts']['part_mean'] - s_out['parts']['part_mean']).pow(2).sum(-1)
            + (d_out['parts']['part_scale'] - s_out['parts']['part_scale']).pow(2).sum(-1)
        ).mean()
        loss_dict['l_bw'] = float(l_bw.item())
        L_part = l_recon + l_sparse + l_rayleigh + l_bw + l_orth + l_eigengap
        loss_dict.update(l_rayleigh=float(l_rayleigh.item()),
                          l_orth=float(l_orth.item()),
                          l_eigengap=float(l_eigengap.item()))

        # ---- Altitude ----
        l_alt = model.alt_pred(d_out['embedding'].detach(), alt_norm)
        if 'alt_logits' in d_out['parts'] and alt_idx is not None:
            l_alt_aux = 0.3 * F.cross_entropy(d_out['parts']['alt_logits'], alt_idx)
            l_alt = l_alt + l_alt_aux
            loss_dict['l_alt_aux'] = float(l_alt_aux.item())

        # Kendall scalarization.
        groups = [L_align, L_distill, L_part, l_alt]
        names = ['align', 'distill', 'part', 'alt']
        total = torch.tensor(0.0, device=device)
        for i, (L, name) in enumerate(zip(groups, names)):
            precision = torch.exp(-self.log_vars[i])
            total = total + precision * L + self.log_vars[i]
            loss_dict[f'G_{name}'] = float(L.item())
        loss_dict['total'] = float(total.item())
        return total, loss_dict
