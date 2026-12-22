"""SUES-200 evaluator (paper-canonical, full 200-tile confusion gallery).

Path-based embedding to support optional `weather_drone_aug` (imgaug Sequential)
applied to drone images on BOTH sides (D->S queries and S->D gallery).
Satellite stays clean. Single-pass, no re-ranking, no TTA.
"""
import os
import time
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn as nn
from PIL import Image

from ..config import CFG
from ..data.transforms import get_drone_transforms


@torch.no_grad()
def _embed_paths(model, paths, alt_idxs, device, cfg=CFG, weather_aug=None,
                 use_alt: bool = True):
    """Embed a list of image paths.

    paths: list[str]
    alt_idxs: list[int] same length, used only if `use_alt`
    weather_aug: optional imgaug Sequential applied to PIL before transforms
    use_alt: pass alt_idx tensor to model.extract_embedding (drone side); for
             satellite side use_alt=False so mean-FiLM is used.
    """
    from ..data.corruption_geo import apply_corruption as apply_weather
    tf = get_drone_transforms("test")

    def load(p):
        im = Image.open(p).convert('RGB')
        if weather_aug is not None:
            im = apply_weather(im, weather_aug)
        return tf(im)

    feats = []
    bs = cfg.EVAL_BATCH_SIZE
    pool = ThreadPoolExecutor(max_workers=max(cfg.EVAL_NUM_WORKERS, 1))
    chunks = [(paths[i:i + bs], alt_idxs[i:i + bs]) for i in range(0, len(paths), bs)]
    pending = pool.map(lambda c: torch.stack([load(p) for p in c[0]]), chunks)
    for (chunk_paths, chunk_alt), imgs in zip(chunks, pending):
        batch = imgs.to(device)
        ai = (torch.tensor(chunk_alt, device=device) if use_alt else None)
        with torch.amp.autocast('cuda', enabled=cfg.USE_AMP):
            feats.append(model.extract_embedding(batch, alt_idx=ai).float().cpu())
    return torch.cat(feats) if feats else torch.empty(0)


def _retrieval(qf, ql, gf, gl):
    sim = qf @ gf.T
    _, rank = sim.sort(1, descending=True)
    N = qf.size(0)
    r1 = r5 = r10 = 0
    ap_sum = 0.0
    for i in range(N):
        m = torch.where(gl[rank[i]] == ql[i])[0]
        if len(m) == 0:
            continue
        f = m[0].item()
        r1 += int(f < 1)
        r5 += int(f < 5)
        r10 += int(f < 10)
        ap_sum += sum((j + 1) / (p.item() + 1) for j, p in enumerate(m)) / len(m)
    return {'R@1': r1 / N * 100, 'R@5': r5 / N * 100,
            'R@10': r10 / N * 100, 'AP': ap_sum / N * 100, 'n': N}


@torch.no_grad()
def evaluate(model, test_ds, device, cfg=CFG, weather_drone_aug=None):
    """SUES-200 evaluation: both directions, per-altitude D->S, full gallery.

    weather_drone_aug: imgaug Sequential applied to drone images only
        (sat stays clean). When None, runs the clean protocol (Tab. 1 of paper).
    """
    model.eval()
    t0 = time.time()
    root = test_ds.root

    # ------------------------------------------------------------------
    # 1) Test-split drone queries (for D->S).
    # ------------------------------------------------------------------
    query_samples = test_ds.samples[::max(int(getattr(cfg, 'EVAL_QUERY_STRIDE', 1)), 1)]
    drone_paths = [s[0] for s in query_samples]
    drone_labels = torch.tensor([s[2] for s in query_samples])
    drone_alts = [int(s[3]) for s in query_samples]
    drone_alt_idxs = [cfg.ALT_TO_IDX.get(s[3], 0) for s in query_samples]
    qf = _embed_paths(model, drone_paths, drone_alt_idxs, device, cfg,
                       weather_aug=weather_drone_aug, use_alt=True)

    # ------------------------------------------------------------------
    # 2) Full satellite gallery: ALL 200 locations (full confusion).
    #    Distractor labels encoded as -1000 - i (never match any query label).
    # ------------------------------------------------------------------
    sat_paths, sat_labels = [], []
    distractor_cnt = 0
    for l in range(1, 201):
        loc = f"{l:04d}"
        sp = os.path.join(root, cfg.SAT_DIR, loc, "0.png")
        if not os.path.exists(sp):
            continue
        sat_paths.append(sp)
        if loc in test_ds.location_to_idx:
            sat_labels.append(test_ds.location_to_idx[loc])
        else:
            sat_labels.append(-1000 - distractor_cnt)
            distractor_cnt += 1
    gf = _embed_paths(model, sat_paths, [0] * len(sat_paths), device, cfg,
                      weather_aug=None, use_alt=False)
    gl = torch.tensor(sat_labels)

    print(f"  Gallery {len(gf)} sat | D->S queries {len(qf)}")

    # ------------------------------------------------------------------
    # 3) D -> S overall + per-altitude
    # ------------------------------------------------------------------
    d2s_overall = _retrieval(qf, drone_labels, gf, gl)
    drone_alts_t = torch.tensor(drone_alts)
    d2s_per_alt = {}
    for alt in sorted(set(drone_alts)):
        mask = drone_alts_t == alt
        if mask.sum() == 0:
            continue
        d2s_per_alt[int(alt)] = _retrieval(qf[mask], drone_labels[mask], gf, gl)

    # ------------------------------------------------------------------
    # 4) S -> D: test-split sat queries vs FULL drone gallery (all 200 locs).
    #    Drone gallery rebuilt with weather_drone_aug applied where given.
    # ------------------------------------------------------------------
    if not getattr(cfg, 'EVAL_S2D', True):
        t = time.time() - t0
        print(f"  D2S R@1 {d2s_overall['R@1']:6.2f}  R@5 {d2s_overall['R@5']:6.2f}"
              f"  R@10 {d2s_overall['R@10']:6.2f}  AP {d2s_overall['AP']:6.2f}  ({t:.1f}s, S2D skipped)")
        return {'D2S': dict(d2s_overall, per_alt=d2s_per_alt), 'inference_time': t}

    drone_gal_paths, drone_gal_labels, drone_gal_alts = [], [], []
    distractor_cnt = 0
    for l in range(1, 201):
        loc = f"{l:04d}"
        ad_root = os.path.join(root, cfg.DRONE_DIR, loc)
        if not os.path.isdir(ad_root):
            continue
        is_distractor = loc not in test_ds.location_to_idx
        loc_label = (test_ds.location_to_idx[loc] if not is_distractor
                     else -1000 - distractor_cnt)
        for alt in cfg.ALTITUDES:
            ad = os.path.join(ad_root, alt)
            if not os.path.isdir(ad):
                continue
            for img in sorted(os.listdir(ad)):
                if img.lower().endswith(('.png', '.jpg', '.jpeg')):
                    drone_gal_paths.append(os.path.join(ad, img))
                    drone_gal_labels.append(loc_label)
                    drone_gal_alts.append(cfg.ALT_TO_IDX.get(alt, 0))
        if is_distractor:
            distractor_cnt += 1
    drone_gal_feats = _embed_paths(model, drone_gal_paths, drone_gal_alts,
                                    device, cfg, weather_aug=weather_drone_aug,
                                    use_alt=True)
    drone_gal_labels_t = torch.tensor(drone_gal_labels)

    test_sat_mask = torch.tensor([lbl >= 0 for lbl in sat_labels])
    s2d_overall = _retrieval(gf[test_sat_mask], gl[test_sat_mask],
                             drone_gal_feats, drone_gal_labels_t)

    t = time.time() - t0
    print(f"  D2S R@1 {d2s_overall['R@1']:6.2f}  R@5 {d2s_overall['R@5']:6.2f}"
          f"  R@10 {d2s_overall['R@10']:6.2f}  AP {d2s_overall['AP']:6.2f}")
    for alt, m in d2s_per_alt.items():
        print(f"     {alt:>4d}m  R@1 {m['R@1']:6.2f}  AP {m['AP']:6.2f}  ({m['n']})")
    print(f"  S2D R@1 {s2d_overall['R@1']:6.2f}  R@5 {s2d_overall['R@5']:6.2f}"
          f"  R@10 {s2d_overall['R@10']:6.2f}  AP {s2d_overall['AP']:6.2f}")
    print(f"  Time {t:.1f}s")
    return {'D2S': dict(d2s_overall, per_alt=d2s_per_alt),
            'S2D': s2d_overall, 'inference_time': t}


def print_model_complexity(model, device, img_size: int = None):
    sz = img_size or CFG.IMG_SIZE
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model.eval()
    dummy = torch.randn(1, 3, sz, sz).to(device)
    gflops = None
    try:
        from thop import profile as thop_profile

        class _Wrap(nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, x):
                return self.m.extract_embedding(x)

        macs, _ = thop_profile(_Wrap(model).to(device), inputs=(dummy,), verbose=False)
        gflops = macs / 1e9
    except Exception:
        pass
    with torch.no_grad():
        for _ in range(10):
            model.extract_embedding(dummy)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(100):
            model.extract_embedding(dummy)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        ms_query = (time.time() - t0) / 100 * 1000
    print(f"  Params {total/1e6:.2f}M | trainable {trainable/1e6:.2f}M"
          f" | GFLOPs {gflops if gflops is not None else 'N/A'} | {ms_query:.1f} ms/query")
    return {'total_params': total, 'trainable_params': trainable,
            'gflops': gflops, 'ms_query': ms_query}
