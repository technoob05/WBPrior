"""SBIR loss for FSCOCO + SketchyCOCO (sketch <-> photo retrieval).

Two embedding streams (sketch, photo, optional edge_map for SketchyCOCO).
Each pair is its own positive (instance-level SBIR), so no class structure.

Loss = InfoNCE(sketch <-> photo) + InfoNCE(edge <-> photo) [if edge present]
       + Circle on the concatenated batch (treats per-instance pairs as
       singleton classes; only the diagonal is positive).

Kendall scalarization with 2 groups (alignment, distillation/edge) so the
sketch-edge auxiliary is automatically down-weighted if it conflicts with the
main sketch-photo objective.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class _InfoNCE(nn.Module):
    def __init__(self, temp: float = 0.07):
        super().__init__()
        self.log_t = nn.Parameter(torch.tensor(temp).log())

    def forward(self, q, r):
        """Symmetric pair-wise InfoNCE; positives = diagonal."""
        t = self.log_t.exp().clamp(0.01, 1.0)
        q = F.normalize(q, dim=-1)
        r = F.normalize(r, dim=-1)
        logits = q @ r.t() / t
        labels = torch.arange(q.size(0), device=q.device)
        return 0.5 * (F.cross_entropy(logits, labels)
                      + F.cross_entropy(logits.t(), labels))


class SBIRLoss(nn.Module):
    """Multi-task SBIR loss with Kendall uncertainty weighting (2 groups)."""

    def __init__(self, temp: float = 0.07, use_edge: bool = False):
        super().__init__()
        self.use_edge = use_edge
        self.nce = _InfoNCE(temp=temp)
        self.nce_edge = _InfoNCE(temp=temp) if use_edge else None
        self.log_vars = nn.Parameter(torch.zeros(2))

    def forward(self, sketch_emb, photo_emb, edge_emb=None):
        loss_dict = {}
        # Group 1: alignment (sketch <-> photo)
        L_align = self.nce(sketch_emb, photo_emb)
        loss_dict['G_align'] = float(L_align.item())

        # Group 2: edge auxiliary (edge_map <-> photo) if present
        if self.use_edge and edge_emb is not None and self.nce_edge is not None:
            L_edge = self.nce_edge(edge_emb, photo_emb)
            loss_dict['G_edge'] = float(L_edge.item())
        else:
            L_edge = sketch_emb.new_zeros(())

        groups = [L_align, L_edge]
        names = ['align', 'edge']
        total = sketch_emb.new_zeros(())
        for i, (L, name) in enumerate(zip(groups, names)):
            precision = torch.exp(-self.log_vars[i])
            total = total + precision * L + self.log_vars[i]
        loss_dict['total'] = float(total.item())
        return total, loss_dict
