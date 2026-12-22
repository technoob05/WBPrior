"""ReID loss for CARGO (aerial-ground person retrieval).

Standard person Re-ID training recipe combined for cross-domain pairs:
- CE_ID with BN-Neck + label smoothing.
- WRT (weighted regularised triplet) on the L2-normalised embedding.
- Bidirectional supervised InfoNCE between aerial and ground streams (pulls
  same-pid pairs across the domain gap, the missing piece in exp9 that lifted
  AG R@1 by +27.5pp).

Kendall scalarization with 3 groups (id / triplet / cross-domain).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .components import SupInfoNCELoss


class _BNNeck(nn.Module):
    """BN-Neck head: BN -> classifier (BN-Neck stops gradients into the
    embedding from the CE branch, standard Re-ID practice)."""

    def __init__(self, embed_dim: int, num_ids: int):
        super().__init__()
        self.bn = nn.BatchNorm1d(embed_dim)
        self.bn.bias.requires_grad = False
        self.classifier = nn.Linear(embed_dim, num_ids, bias=False)

    def forward(self, emb):
        bn = self.bn(emb)
        return self.classifier(bn), bn


class _WRTLoss(nn.Module):
    """Weighted Regularised Triplet (WRT). Soft-margin, no fixed margin."""

    def __init__(self):
        super().__init__()

    def forward(self, emb, labels):
        emb = F.normalize(emb, dim=-1)
        sim = emb @ emb.t()
        N = emb.size(0)
        labels = labels.view(-1, 1)
        pos_mask = labels.eq(labels.t()).float() - torch.eye(N, device=emb.device)
        neg_mask = 1.0 - labels.eq(labels.t()).float()

        # Softmax weights over positives (lower sim = harder pos = higher weight).
        d_pos = (1.0 - sim).masked_fill(pos_mask <= 0, -1e9)
        w_pos = F.softmax(d_pos, dim=1)
        d_pos_w = (w_pos * (1.0 - sim) * pos_mask).sum(1)
        # Softmax weights over negatives (higher sim = harder neg).
        d_neg = (1.0 - sim).masked_fill(neg_mask <= 0, 1e9)
        w_neg = F.softmax(-d_neg, dim=1)
        d_neg_w = (w_neg * (1.0 - sim) * neg_mask).sum(1)
        # Soft-margin: log(1 + exp(d_pos - d_neg)).
        diff = d_pos_w - d_neg_w
        return F.softplus(diff).mean()


class ReIDLoss(nn.Module):
    """Cross-domain Re-ID multi-task loss with Kendall weighting (3 groups)."""

    def __init__(self, num_ids: int, embed_dim: int = 768,
                 ce_smoothing: float = 0.1, nce_temp: float = 0.05):
        super().__init__()
        self.bn_neck = _BNNeck(embed_dim, num_ids)
        self.ce = nn.CrossEntropyLoss(label_smoothing=ce_smoothing)
        self.wrt = _WRTLoss()
        self.bidir_nce = SupInfoNCELoss(temp=nce_temp)
        self.log_vars = nn.Parameter(torch.zeros(3))

    def forward(self, aerial_emb, ground_emb, pid_labels):
        """aerial_emb / ground_emb : (B, D), already normalised in the model
        head's L2 step. pid_labels : (B,)."""
        all_emb = torch.cat([aerial_emb, ground_emb], dim=0)
        all_lbl = torch.cat([pid_labels, pid_labels], dim=0)

        # Group 1: CE_ID via BN-Neck.
        logits, _ = self.bn_neck(all_emb)
        L_id = self.ce(logits, all_lbl)
        # Group 2: WRT triplet on the joint batch.
        L_tri = self.wrt(all_emb, all_lbl)
        # Group 3: bidirectional supervised InfoNCE across the domain gap.
        L_cd = 0.5 * (self.bidir_nce(aerial_emb, ground_emb, pid_labels)
                      + self.bidir_nce(ground_emb, aerial_emb, pid_labels))

        groups = [L_id, L_tri, L_cd]
        names = ['id', 'tri', 'cd']
        loss_dict = {}
        total = aerial_emb.new_zeros(())
        for i, (L, name) in enumerate(zip(groups, names)):
            precision = torch.exp(-self.log_vars[i])
            total = total + precision * L + self.log_vars[i]
            loss_dict[f'G_{name}'] = float(L.item())
        loss_dict['total'] = float(total.item())
        return total, loss_dict
