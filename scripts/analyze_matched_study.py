"""Aggregate the matched aggregation/assignment study.

Reads every <runs>/<name>/severity/{severity.json,hits.npz} and reports, per
corruption severity, the mean corrupted R@1 of each arm (averaged over seeds
and the nine conditions) and paired-bootstrap confidence intervals for the
difference between arms. All arms are scored on the same fixed query subset, so
the bootstrap resamples queries jointly across seeds and conditions.

Usage:
    python scripts/analyze_matched_study.py --runs <dir> --out <dir>
"""
import argparse
import json
import os
import re

import numpy as np

CONDITIONS = [
    "gaussian_noise", "shot_noise", "speckle_noise", "iso_noise",
    "defocus_blur", "motion_blur", "pixelate", "perspective", "rotation",
]
ARM_BY_PREFIX = {
    "mean": "mean", "meanstd": "mean_std", "bw": "bw",
    "proto_mean": "proto_mean", "proto_bw": "proto_bw",
    "min_mean": "min_mean", "min_bw": "min_bw",
}


def load_runs(runs_dir):
    found = {}
    for name in sorted(os.listdir(runs_dir)):
        sev_dir = os.path.join(runs_dir, name, "severity")
        meta_path = os.path.join(sev_dir, "severity.json")
        if not os.path.exists(meta_path):
            continue
        with open(meta_path) as f:
            meta = json.load(f)
        hits = np.load(os.path.join(sev_dir, "hits.npz"))
        prefix = name.rsplit("_s", 1)[0]
        key = ARM_BY_PREFIX.get(prefix)
        if key is None:
            continue
        found.setdefault(key, {})[int(name.rsplit("_s", 1)[1])] = (meta, hits)
    return found


def stack(runs, seeds, severity):
    """(seeds, conditions, queries) array of top-1 hits."""
    return np.stack([
        np.stack([runs[s][1][f"s{severity}_{c}"] for c in CONDITIONS])
        for s in seeds
    ]).astype(np.float32)


def clean_stack(runs, seeds):
    return np.stack([runs[s][1]["clean"] for s in seeds]).astype(np.float32)


def paired_gain(a, b, rng, n_boot=4000):
    """Mean of (a - b) in pp with a paired bootstrap CI over queries."""
    per_query = (a - b).mean(axis=tuple(range(a.ndim - 1))) * 100.0
    point = float(per_query.mean())
    n = per_query.shape[0]
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = per_query[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    runs = load_runs(args.runs)
    os.makedirs(args.out, exist_ok=True)

    summary = {"arms": {}, "contrasts": {}}
    for arm, by_seed in runs.items():
        seeds = sorted(by_seed)
        first = by_seed[seeds[0]][0]
        clean = clean_stack(by_seed, seeds)
        entry = {
            "seeds": seeds,
            "n_queries": first["n_queries"],
            "img_size": first["img_size"],
            "clean_R@1": float(clean.mean() * 100),
            "clean_R@1_by_seed": {str(s): float(clean[i].mean() * 100)
                                  for i, s in enumerate(seeds)},
            "corrupt_mean_R@1": {},
        }
        for sev in range(1, 6):
            key = f"s{sev}_{CONDITIONS[0]}"
            if key not in by_seed[seeds[0]][1]:
                continue
            arr = stack(by_seed, seeds, sev)
            entry["corrupt_mean_R@1"][str(sev)] = float(arr.mean() * 100)
        summary["arms"][arm] = entry

    pairs = [("bw", "mean"), ("bw", "mean_std"), ("mean_std", "mean"),
             ("proto_bw", "proto_mean"), ("min_bw", "min_mean")]
    for left, right in pairs:
        if left not in runs or right not in runs:
            continue
        seeds = sorted(set(runs[left]) & set(runs[right]))
        if not seeds:
            continue
        out = {"seeds": seeds, "clean": None, "severity": {}}
        out["clean"] = paired_gain(clean_stack(runs[left], seeds),
                                   clean_stack(runs[right], seeds), rng)
        for sev in range(1, 6):
            if f"s{sev}_{CONDITIONS[0]}" not in runs[left][seeds[0]][1]:
                continue
            out["severity"][str(sev)] = paired_gain(
                stack(runs[left], seeds, sev), stack(runs[right], seeds, sev), rng)
        summary["contrasts"][f"{left}_minus_{right}"] = out

    with open(os.path.join(args.out, "matched_study_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("arm            seeds  clean   sev1   sev2   sev3   sev4   sev5")
    for arm, e in summary["arms"].items():
        cells = [e["corrupt_mean_R@1"].get(str(s)) for s in range(1, 6)]
        print(f"{arm:14s} {len(e['seeds']):>5d}  {e['clean_R@1']:5.2f} "
              + " ".join(f"{c:6.2f}" if c is not None else "   -  " for c in cells))
    for name, c in summary["contrasts"].items():
        print(name, "seeds", c["seeds"])
        print("   clean  %+.2f [%+.2f, %+.2f]" % tuple(c["clean"]))
        for sev, v in c["severity"].items():
            print("   sev %s  %+.2f [%+.2f, %+.2f]" % ((sev,) + tuple(v)))


if __name__ == "__main__":
    main()
