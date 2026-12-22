"""DenseUAV evaluator (paper-strict: NO re-ranking, NO TTA).

Single-pass cosine retrieval on the full satellite gallery across 3 heights
(H80/H90/H100). Reports R@1/R@5/R@10/R@top1/AP/SDM@{1,3,5} for BOTH
D->S and S->D. SDM uses Dense_GPS_ALL.txt (shipped with the dataset). If
the GPS file is missing, SDM@k entries are None.
"""
import os
import time

import numpy as np
import torch
from PIL import Image

from ..config import CFG
from ..data.denseuav import _find_image
from ..data.transforms import get_drone_transforms


def _folder_id(path: str) -> str:
    parts = os.path.normpath(path).split(os.sep)
    return parts[-2] if len(parts) >= 2 else ""


def load_dense_gps(dataset_root: str):
    """Parse Dense_GPS_ALL.txt -> {folder_id: [lon, lat]}. Returns None if missing."""
    p = os.path.join(dataset_root, CFG.DENSE_GPS_FILE)
    if not os.path.isfile(p):
        return None
    out = {}
    with open(p, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            key = parts[0].replace('\\', '/').split('/')[-2]
            try:
                t1, t2 = parts[1], parts[2]
                lon = float(t1.split('E')[-1]) if 'E' in t1.upper() else float(t1)
                lat = float(t2.split('N')[-1]) if 'N' in t2.upper() else float(t2)
                out[key] = [lon, lat]
            except (ValueError, IndexError):
                continue
    return out or None


def _sdm_score(distance, K: int) -> float:
    d = np.asarray(distance[:K], dtype=np.float64)
    w = np.ones(K) - np.arange(K) / K
    return float(np.sum(w * (1.0 / np.exp(d * 5000.0))) / (w.sum() + 1e-12))


@torch.no_grad()
def _embed_paths(model, paths, alt_idxs, device, cfg, weather_aug=None,
                  use_alt: bool = True):
    """Embed images. `alt_idxs` are passed only when `use_alt=True` (drone
    side); satellite uses mean-FiLM via alt_idx=None."""
    from ..data.corruption_geo import apply_corruption as apply_weather
    tf = get_drone_transforms("test")
    feats = []
    bs = cfg.EVAL_BATCH_SIZE
    for i in range(0, len(paths), bs):
        chunk_paths = paths[i:i + bs]
        chunk_alt = alt_idxs[i:i + bs]
        imgs = []
        for p in chunk_paths:
            im = Image.open(p).convert('RGB')
            if weather_aug is not None:
                im = apply_weather(im, weather_aug)
            imgs.append(tf(im))
        batch = torch.stack(imgs).to(device)
        ai = (torch.tensor(chunk_alt, device=device) if use_alt else None)
        with torch.amp.autocast('cuda', enabled=cfg.USE_AMP):
            feats.append(model.extract_embedding(batch, alt_idx=ai).float().cpu())
    return torch.cat(feats) if feats else torch.empty(0)


def _retrieval(query_feats, query_labels, gal_feats, gal_labels,
               query_paths=None, gal_paths=None, gps=None):
    sim = query_feats @ gal_feats.T
    _, rank = sim.sort(1, descending=True)
    N, G = query_feats.size(0), gal_feats.size(0)
    top1_pct = max(1, int(G * 0.01))
    r1 = r5 = r10 = r_top1pct = 0
    ap_sum = 0.0
    sdm_sum = {1: 0.0, 3: 0.0, 5: 0.0}
    sdm_cnt = {1: 0, 3: 0, 5: 0}
    max_K = 5
    for i in range(N):
        m = torch.where(gal_labels[rank[i]] == query_labels[i])[0]
        if len(m) == 0:
            continue
        f = m[0].item()
        r1 += int(f < 1)
        r5 += int(f < 5)
        r10 += int(f < 10)
        r_top1pct += int(f < top1_pct)
        ap_sum += sum((j + 1) / (p.item() + 1) for j, p in enumerate(m)) / len(m)
        if gps is not None and query_paths is not None and gal_paths is not None and rank.size(1) >= max_K:
            qkey = _folder_id(query_paths[i])
            qpos = gps.get(qkey)
            if qpos is None:
                continue
            dists, ok = [], True
            for kk in range(max_K):
                gi = int(rank[i, kk].item())
                gpos = gps.get(_folder_id(gal_paths[gi]))
                if gpos is None:
                    ok = False
                    break
                dists.append(float(np.linalg.norm(np.array(gpos) - np.array(qpos))))
            if ok:
                d = np.array(dists)
                for K in (1, 3, 5):
                    sdm_sum[K] += _sdm_score(d, K)
                    sdm_cnt[K] += 1
    out = {'R@1': r1 / N * 100, 'R@5': r5 / N * 100, 'R@10': r10 / N * 100,
           'R@top1': r_top1pct / N * 100, 'AP': ap_sum / N * 100, 'n': N}
    for K in (1, 3, 5):
        out[f'SDM@{K}'] = (sdm_sum[K] / sdm_cnt[K] * 100) if sdm_cnt[K] > 0 else None
    return out


@torch.no_grad()
def evaluate(model, test_ds, device, cfg=CFG, weather_drone_aug=None):
    """No re-ranking, no TTA. Reports both D->S and S->D.

    Note on SDM: place `Dense_GPS_ALL.txt` (shipped with DenseUAV) under
    `cfg.DENSEUAV_ROOT`; otherwise SDM@k entries will be None.
    """
    model.eval()
    t0 = time.time()
    gps = load_dense_gps(cfg.DENSEUAV_ROOT or test_ds.root)
    if gps is None:
        print(f"  [GPS] {cfg.DENSE_GPS_FILE} not found -- SDM@k will be None.")

    # Drone queries (test-split query_drone) + their paths + altitude bins.
    query_paths = [test_ds.samples[i][0] for i in range(len(test_ds))]
    query_labels = torch.tensor([test_ds.samples[i][2] for i in range(len(test_ds))])
    query_alt_idxs = [cfg.ALT_TO_IDX.get(test_ds.samples[i][3], 1)
                      for i in range(len(test_ds))]
    qf = _embed_paths(model, query_paths, query_alt_idxs, device, cfg,
                       weather_aug=weather_drone_aug, use_alt=True)

    # Satellite gallery: every test-split folder x H80/H90/H100.
    sat_paths, sat_labels = [], []
    drone_folder_to_label = test_ds.drone_folder_to_label
    for folder_name, lbl in drone_folder_to_label.items():
        sat_dir = os.path.join(test_ds.sat_root, folder_name)
        if not os.path.isdir(sat_dir):
            continue
        for h in cfg.HEIGHTS:
            sp = _find_image(sat_dir, h)
            if sp is not None:
                sat_paths.append(sp)
                sat_labels.append(lbl)
    # Satellite uses mean-FiLM (paper Sec.3.3): no altitude metadata.
    sf = _embed_paths(model, sat_paths, [0] * len(sat_paths), device, cfg,
                       weather_aug=None, use_alt=False)
    sat_labels_t = torch.tensor(sat_labels)

    print(f"  Gallery {len(sf)} sat | D->S queries {len(qf)} | S->D queries {len(sf)}")

    d2s = _retrieval(qf, query_labels, sf, sat_labels_t,
                     query_paths=query_paths, gal_paths=sat_paths, gps=gps)
    # S->D: satellite as queries, drone (all heights x all test folders) as gallery.
    s2d = _retrieval(sf, sat_labels_t, qf, query_labels,
                     query_paths=sat_paths, gal_paths=query_paths, gps=gps)

    t = time.time() - t0
    print(f"\n  DenseUAV (paper-strict, no re-rank, no TTA)  --  {t:.1f}s")
    for tag, m in [('D2S', d2s), ('S2D', s2d)]:
        sdm = "  ".join([f"SDM@{K} {m[f'SDM@{K}']:.2f}" if m[f'SDM@{K}'] is not None
                          else f"SDM@{K} n/a" for K in (1, 3, 5)])
        print(f"  {tag} R@1 {m['R@1']:6.2f}  R@5 {m['R@5']:6.2f}  R@10 {m['R@10']:6.2f}"
              f"  R@top1 {m['R@top1']:6.2f}  AP {m['AP']:6.2f}  {sdm}")
    return {'D2S': d2s, 'S2D': s2d, 'inference_time': t}
