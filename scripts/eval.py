"""Evaluate a WBPrior checkpoint (clean retrieval). Dispatched by `cfg.DATASET`."""
import argparse
import json
import os

import torch

from wbprior.checkpoints import load_checkpoint, load_model_state
from wbprior.config import load_config
from wbprior.data import (
    SUES200Dataset, University1652TestDataset, DenseUAVDataset,
    FSCOCODataset, SketchyCocoSceneDataset, CARGOEvalDataset,
    get_drone_transforms,
)
from wbprior.engine import (
    evaluate_sues200, evaluate_uni1652, evaluate_denseuav,
    evaluate_fscoco, evaluate_sketchy_coco, evaluate_cargo,
    print_model_complexity,
)
from wbprior.models import WBPriorModel


def _build(cfg):
    if cfg.DATASET == 'sues200':
        return SUES200Dataset(cfg.SUES_ROOT, 'test',
                                transform=get_drone_transforms("test")), evaluate_sues200
    if cfg.DATASET == 'university1652':
        return University1652TestDataset(cfg.DATA_ROOT or cfg.SUES_ROOT), evaluate_uni1652
    if cfg.DATASET == 'denseuav':
        return DenseUAVDataset(cfg.DENSEUAV_ROOT, 'test',
                                transform=get_drone_transforms("test")), evaluate_denseuav
    if cfg.DATASET == 'fscoco':
        return FSCOCODataset(cfg.FSCOCO_ROOT, mode='val_normal',
                              sketch_transform=get_drone_transforms("test"),
                              photo_transform=get_drone_transforms("test")), evaluate_fscoco
    if cfg.DATASET == 'sketchy_coco':
        return SketchyCocoSceneDataset(cfg.SKETCHY_COCO_ROOT, split='val'), evaluate_sketchy_coco
    if cfg.DATASET == 'cargo':
        q = CARGOEvalDataset(cfg.CARGO_ROOT, 'query')
        g = CARGOEvalDataset(cfg.CARGO_ROOT, 'gallery')
        return (q, g), evaluate_cargo
    raise ValueError(f"Unknown cfg.DATASET={cfg.DATASET!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument(
        "--allow-legacy-checkpoint",
        action="store_true",
        help="Allow metadata-free checkpoints with YAML-owned configuration.",
    )
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = load_checkpoint(
        args.ckpt,
        cfg,
        allow_legacy_checkpoint=args.allow_legacy_checkpoint,
    )
    test_obj, eval_fn = _build(cfg)

    model = WBPriorModel(checkpoint.num_classes, cfg=cfg).to(device)
    load_model_state(model, checkpoint)
    model.eval()
    print_model_complexity(model, device)

    if isinstance(test_obj, tuple):
        metrics = eval_fn(model, test_obj[0], test_obj[1], device, cfg)
    else:
        metrics = eval_fn(model, test_obj, device, cfg)

    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    out = os.path.join(cfg.OUTPUT_DIR, f'wbprior_{cfg.DATASET}_eval.json')
    with open(out, 'w') as f:
        json.dump(metrics, f, indent=2, default=str)
    print(f"Eval JSON -> {out}")


if __name__ == "__main__":
    main()
