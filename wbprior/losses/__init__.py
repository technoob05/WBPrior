"""WBPrior loss components and the unified WBPLoss."""
from .components import (
    SupInfoNCELoss, CircleLoss, ProxyAnchorLoss, UAPALoss,
    CrossDistillationLoss, EMADistillationLoss, VICRegLoss,
    PatchNCELoss, CrossViewGraphConsistencyLoss, PrototypeDiversityLoss,
)
from .wbp_loss import WBPLoss, cross_view_sinkhorn
from .sbir_loss import SBIRLoss
from .reid_loss import ReIDLoss

__all__ = [
    "WBPLoss", "SBIRLoss", "ReIDLoss", "cross_view_sinkhorn",
    "SupInfoNCELoss", "CircleLoss", "ProxyAnchorLoss", "UAPALoss",
    "CrossDistillationLoss", "EMADistillationLoss", "VICRegLoss",
    "PatchNCELoss", "CrossViewGraphConsistencyLoss", "PrototypeDiversityLoss",
]
