"""Conditional Altitude FiLM (predicts modulation from CLS token).

Differs from SkyPart's `DeepAltitudeFiLM` (per-altitude lookup of learnable
gamma/beta vectors). WBPrior predicts (gamma, beta) on the fly from the CLS
token via a tiny MLP, plus an auxiliary altitude classifier head trained
with cross-entropy supervision when altitude metadata is available.
"""
import torch
import torch.nn as nn


class ConditionalAltitudeFiLM(nn.Module):
    def __init__(self, cls_dim: int = 384, part_dim: int = 256,
                 num_altitudes: int = 4, hidden: int = 64):
        super().__init__()
        self.alt_encoder = nn.Sequential(
            nn.Linear(cls_dim, hidden), nn.GELU(), nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
        )
        self.gamma_head = nn.Linear(hidden, part_dim)
        self.beta_head = nn.Linear(hidden, part_dim)
        nn.init.zeros_(self.gamma_head.weight)
        nn.init.ones_(self.gamma_head.bias)
        nn.init.zeros_(self.beta_head.weight)
        nn.init.zeros_(self.beta_head.bias)
        self.aux_cls_head = nn.Linear(hidden, num_altitudes)

    def forward(self, feat: torch.Tensor, cls_token: torch.Tensor):
        alt_emb = self.alt_encoder(cls_token)
        gamma = self.gamma_head(alt_emb).unsqueeze(1)
        beta = self.beta_head(alt_emb).unsqueeze(1)
        alt_logits = self.aux_cls_head(alt_emb)
        return feat * gamma + beta, alt_logits
