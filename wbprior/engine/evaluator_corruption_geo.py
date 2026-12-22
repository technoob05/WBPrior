"""Corruption-Geo evaluator (Hendrycks 9-cond x severity 5).

Loops the augmenters from `data/corruption_geo.py` over a UAV base evaluator
(SUES-200 / Uni-1652 / DenseUAV) and reports:

    per-condition R@1/AP for D->S and S->D
    mean over 9 corrupt conds (`mean_corrupt_R@1`)
    mCE-Geo against the per-condition SUES-200 IBN reference, if one is given (lower = better)
    per-group means over {sensor, optical, geometric}
"""
import torch

from ..config import CFG
from ..data.corruption_geo import (
    CORRUPTION_CONDITIONS, build_corruption_augmenters,
    mce_geo, group_means,
)


@torch.no_grad()
def evaluate_corruption(model, test_ds, device, base_evaluate_fn, cfg=CFG, *, reference=None):
    """`base_evaluate_fn(model, test_ds, device, cfg, weather_drone_aug=...)`
    must accept a `weather_drone_aug` keyword and return
    `{'D2S': {'R@1', 'AP'}, 'S2D': {'R@1', 'AP'}}`.
    """
    severity = getattr(cfg, 'CORRUPTION_SEVERITY', 5)
    if reference is not None and severity != 5:
        raise ValueError("mCE-Geo requires severity 5 to match the SUES-200 IBN reference")
    for direction in ('D2S', 'S2D') if reference is not None else ():
        if direction not in reference:
            raise ValueError(f"reference missing {direction}")
        mce_geo(reference[direction], reference[direction])
    augs = build_corruption_augmenters(severity)
    assert len(augs) == len(CORRUPTION_CONDITIONS) == 10
    model.eval()

    per_cond = {}
    for cond, aug in zip(CORRUPTION_CONDITIONS, augs):
        print(f"\n  >> Corruption: {cond}")
        per_cond[cond] = base_evaluate_fn(model, test_ds, device, cfg,
                                            weather_drone_aug=aug)

    # Aggregate per direction.
    summary = {'per_condition': per_cond}
    directions = [d for d in ('D2S', 'S2D') if d in per_cond['normal']]
    if not directions:
        raise ValueError("base evaluator returned no D2S or S2D results")
    for direction in directions:
        r1_by_cond = {c: per_cond[c][direction]['R@1'] for c in CORRUPTION_CONDITIONS}
        ap_by_cond = {c: per_cond[c][direction]['AP'] for c in CORRUPTION_CONDITIONS}
        clean_r1 = r1_by_cond['normal']
        mean_corrupt_r1 = sum(v for k, v in r1_by_cond.items() if k != 'normal') / 9
        mean_corrupt_ap = sum(v for k, v in ap_by_cond.items() if k != 'normal') / 9
        summary[direction] = {
            'clean_R@1': clean_r1,
            'mean_corrupt_R@1': mean_corrupt_r1,
            'mean_corrupt_AP': mean_corrupt_ap,
            'mCE_geo': (None if reference is None
                        else mce_geo(r1_by_cond, reference[direction])),
            'group_means_R@1': group_means(r1_by_cond),
            'r1_per_cond': r1_by_cond,
            'ap_per_cond': ap_by_cond,
        }

    print("\n  ============ Corruption-Geo summary ============")
    for direction in directions:
        s = summary[direction]
        gm = s['group_means_R@1']
        print(f"  {direction} clean R@1 {s['clean_R@1']:6.2f}"
              f" | mean corrupt R@1 {s['mean_corrupt_R@1']:6.2f}"
              + ("" if s['mCE_geo'] is None else f" | mCE-Geo {s['mCE_geo']:.3f}"))
        print(f"      sensor {gm['sensor']:6.2f}  optical {gm['optical']:6.2f}"
              f"  geometric {gm['geometric']:6.2f}")
    return summary
