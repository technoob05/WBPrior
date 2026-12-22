"""Corruption-severity sweep for a SUES-200 checkpoint (drone -> satellite).

Evaluates the nine Corruption-Geo conditions at severities 1..5 on a fixed,
deterministic subsample of the test queries (every EVAL_QUERY_STRIDE-th query)
against the full 200-tile satellite gallery. Besides aggregate R@1 / R@10 it
stores the per-query top-1 hit vector for every (severity, condition), so two
checkpoints can be compared with a paired bootstrap on identical queries.

Usage:
    python scripts/eval_severity.py --config <yaml> --ckpt <pth> --out <dir> \
        [--stride 6] [--severities 1 2 3 4 5] [--set KEY=VALUE ...]
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import yaml

from wbprior.checkpoints import load_checkpoint, load_model_state
from wbprior.config import load_config
from wbprior.data import SUES200Dataset, get_drone_transforms
from wbprior.data.corruption_geo import (
    CORRUPTION_CONDITIONS, GROUPS, build_corruption_augmenters,
)
from wbprior.engine.evaluator_sues200 import _embed_paths
from wbprior.models import WBPriorModel


def _gallery(test_ds, cfg):
    paths, labels, distractors = [], [], 0
    for loc_id in range(1, 201):
        loc = f"{loc_id:04d}"
        path = os.path.join(test_ds.root, cfg.SAT_DIR, loc, "0.png")
        if not os.path.exists(path):
            continue
        paths.append(path)
        if loc in test_ds.location_to_idx:
            labels.append(test_ds.location_to_idx[loc])
        else:
            labels.append(-1000 - distractors)
            distractors += 1
    return paths, torch.tensor(labels)


def _hits(qf, ql, gf, gl):
    sim = qf @ gf.T
    top = sim.topk(10, dim=1).indices
    ranked = gl[top]
    match = ranked == ql[:, None]
    return match[:, 0].numpy().astype(np.uint8), match.any(dim=1).numpy().astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=6)
    ap.add_argument("--severities", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()

    cfg = load_config(args.config)
    for item in args.set:
        key, value = item.split("=", 1)
        if not hasattr(cfg, key):
            raise KeyError(f"Unknown config key: {key}")
        setattr(cfg, key, yaml.safe_load(value))
    raw = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    for key in ("AGGREGATION", "ASSIGNMENT"):
        if key in raw["config"]:
            setattr(cfg, key, raw["config"][key])
    cfg.EVAL_QUERY_STRIDE = args.stride
    checkpoint = load_checkpoint(args.ckpt, cfg)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = WBPriorModel(checkpoint.num_classes, cfg=cfg).to(device)
    load_model_state(model, checkpoint)
    model.eval()

    test_ds = SUES200Dataset(cfg.SUES_ROOT, "test", transform=get_drone_transforms("test"))
    samples = test_ds.samples[::max(args.stride, 1)]
    q_paths = [s[0] for s in samples]
    q_labels = torch.tensor([s[2] for s in samples])
    q_alts = [cfg.ALT_TO_IDX.get(s[3], 0) for s in samples]
    g_paths, g_labels = _gallery(test_ds, cfg)
    gf = _embed_paths(model, g_paths, [0] * len(g_paths), device, cfg,
                      weather_aug=None, use_alt=False)

    os.makedirs(args.out, exist_ok=True)
    store, table = {}, {}
    t0 = time.time()
    qf = _embed_paths(model, q_paths, q_alts, device, cfg, weather_aug=None, use_alt=True)
    top1, top10 = _hits(qf, q_labels, gf, g_labels)
    store["clean"] = top1
    table["clean"] = {"R@1": float(top1.mean() * 100), "R@10": float(top10.mean() * 100)}
    print(f"clean R@1 {table['clean']['R@1']:.2f}  n={len(top1)}", flush=True)

    conditions = [c for c in CORRUPTION_CONDITIONS if c != "normal"]
    for sev in args.severities:
        augs = dict(zip(CORRUPTION_CONDITIONS, build_corruption_augmenters(sev)))
        per = {}
        for cond in conditions:
            qf = _embed_paths(model, q_paths, q_alts, device, cfg,
                              weather_aug=augs[cond], use_alt=True)
            top1, top10 = _hits(qf, q_labels, gf, g_labels)
            store[f"s{sev}_{cond}"] = top1
            per[cond] = {"R@1": float(top1.mean() * 100), "R@10": float(top10.mean() * 100)}
        mean_r1 = float(np.mean([per[c]["R@1"] for c in conditions]))
        groups = {g: float(np.mean([per[c]["R@1"] for c in cs])) for g, cs in GROUPS.items()}
        table[f"severity_{sev}"] = {"per_condition": per, "mean_R@1": mean_r1, "groups": groups}
        print(f"severity {sev}: mean corrupt R@1 {mean_r1:.2f}  ({time.time() - t0:.0f}s)", flush=True)

    np.savez_compressed(os.path.join(args.out, "hits.npz"), **store)
    meta = {
        "checkpoint": os.path.basename(args.ckpt),
        "epoch": raw.get("epoch"),
        "aggregation": cfg.AGGREGATION,
        "assignment": cfg.ASSIGNMENT,
        "seed": raw["config"].get("SEED"),
        "img_size": cfg.IMG_SIZE,
        "query_stride": args.stride,
        "n_queries": int(len(q_paths)),
        "gallery": int(len(g_paths)),
        "results": table,
    }
    with open(os.path.join(args.out, "severity.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
