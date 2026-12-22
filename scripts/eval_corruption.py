"""Evaluate WBPrior under Corruption-Geo (Hendrycks 9-cond x severity 5).

Drone images are corrupted; satellite stays clean. Reports per-condition
R@1/AP for D->S and S->D, plus mCE-Geo and per-group means
(sensor / optical / geometric).

Only UAV datasets (sues200 / university1652 / denseuav) are supported -- the
benchmark is designed for cross-view drone retrieval.

Usage:
    python scripts/eval_corruption.py --config configs/corruption_geo/sues200.yaml --ckpt <pth> [--reference-json <ibn.json>]
"""
import argparse
import hashlib
import json
import os

import torch

from wbprior.checkpoints import load_checkpoint, load_model_state
from wbprior.config import load_config
from wbprior.data.corruption_geo import load_mce_reference
from wbprior.data import (
    SUES200Dataset, University1652TestDataset, DenseUAVDataset,
    get_drone_transforms,
)
from wbprior.engine import (
    evaluate_sues200, evaluate_uni1652, evaluate_denseuav, evaluate_corruption,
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
    raise ValueError(
        f"Corruption-Geo is UAV-only; got cfg.DATASET={cfg.DATASET!r}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--reference-json", default=None,
                    help="SUES-200 IBN-Net50-a severity-5 R@1 values; without it mCE-Geo is not reported")
    ap.add_argument(
        "--allow-legacy-checkpoint",
        action="store_true",
        help="Allow metadata-free checkpoints with YAML-owned configuration.",
    )
    args = ap.parse_args()

    reference = load_mce_reference(args.reference_json) if args.reference_json else None
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = load_checkpoint(
        args.ckpt,
        cfg,
        allow_legacy_checkpoint=args.allow_legacy_checkpoint,
    )
    test_ds, base_eval = _build(cfg)

    model = WBPriorModel(checkpoint.num_classes, cfg=cfg).to(device)
    load_model_state(model, checkpoint)
    model.eval()

    metrics = evaluate_corruption(model, test_ds, device, base_eval, cfg, reference=reference)
    if reference is not None:
        with open(args.reference_json, 'rb') as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        metrics['mCE_geo_reference'] = {
            'experiment': 'SUES-200 IBN', 'assumed_reference_severity': 5,
            'sha256': digest, 'denominator_floor_pp': 5.0,
        }
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    out = os.path.join(cfg.OUTPUT_DIR, f'wbprior_{cfg.DATASET}_corruption.json')
    with open(out, 'w') as f:
        json.dump(metrics, f, indent=2, default=str)
    print(f"Corruption-Geo JSON -> {out}")


if __name__ == "__main__":
    main()
