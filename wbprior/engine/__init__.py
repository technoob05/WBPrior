"""WBPrior training and evaluation loops.

Six per-benchmark evaluators + Corruption-Geo wrapper:
- evaluator_sues200       UAV cross-view, full 200-tile gallery
- evaluator_uni1652       UAV cross-view, 4-folder asymmetric protocol
- evaluator_denseuav      UAV cross-view, full sat gallery x 3 heights
- evaluator_fscoco        cross-domain instance SBIR
- evaluator_sketchy_coco  cross-domain scene SBIR
- evaluator_cargo         aerial-ground person Re-ID (4 protocols)
- evaluator_corruption_geo  Hendrycks 10-cond wrapper around any UAV evaluator
"""
from .trainer import EMAModel, set_seed, train_one_epoch, cosine_lr
from .trainer_sbir import train_one_epoch_sbir
from .trainer_reid import train_one_epoch_reid
from .evaluator_sues200 import evaluate as evaluate_sues200, print_model_complexity
from .evaluator_uni1652 import evaluate as evaluate_uni1652
from .evaluator_denseuav import evaluate as evaluate_denseuav
from .evaluator_fscoco import evaluate as evaluate_fscoco
from .evaluator_sketchy_coco import evaluate as evaluate_sketchy_coco
from .evaluator_cargo import evaluate as evaluate_cargo
from .evaluator_corruption_geo import evaluate_corruption

__all__ = [
    "EMAModel", "set_seed", "train_one_epoch", "cosine_lr",
    "train_one_epoch_sbir", "train_one_epoch_reid",
    "evaluate_sues200", "evaluate_uni1652", "evaluate_denseuav",
    "evaluate_fscoco", "evaluate_sketchy_coco", "evaluate_cargo",
    "evaluate_corruption", "print_model_complexity",
]
