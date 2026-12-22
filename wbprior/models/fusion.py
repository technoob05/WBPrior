"""TwoWayFusionGate (parts + CLS).

The Laplacian eigenbasis already encodes the patch-affinity structure that a
graph readout would learn, so a separate graph branch is redundant in this
design. Initialised biased toward parts (logits [0.6, -0.3]).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TwoWayFusionGate(nn.Module):
    def __init__(self, embed_dim: int = 768):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim // 2), nn.ReLU(inplace=True),
            nn.Linear(embed_dim // 2, 2),
        )
        with torch.no_grad():
            self.gate[-1].bias.copy_(torch.tensor([0.6, -0.3]))

    def forward(self, part_emb, cls_emb):
        combined = torch.cat([part_emb, cls_emb], dim=-1)
        weights = F.softmax(self.gate(combined), dim=-1)
        fused = weights[:, 0:1] * part_emb + weights[:, 1:2] * cls_emb
        return F.normalize(fused, dim=-1)
