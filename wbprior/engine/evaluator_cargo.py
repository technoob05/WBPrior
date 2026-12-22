"""CARGO (VDT-AGPReID) evaluator with 4 official protocols.

ALL: all-vs-all, original camid (0..12).
GG : ground-only (cams 6..13) query+gallery.
AA : aerial-only (cams 1..5) query+gallery.
AG : ALL data, camid relabelled to {Aerial:0, Ground:1} -- forces cross-domain
     pairs (junk filter removes same-camid matches).

Person Re-ID metrics: CMC R@1/5/10 + mAP. Junk = same pid AND same camid.
"""
import numpy as np
import torch
from torch.utils.data import DataLoader

from ..config import CFG
from ..data.cargo import CARGOEvalDataset


@torch.no_grad()
def _embed_loader(model, dataset, device, cfg):
    loader = DataLoader(dataset, batch_size=cfg.EVAL_BATCH_SIZE,
                        num_workers=cfg.EVAL_NUM_WORKERS, pin_memory=True)
    feats, pids, cams, is_aerials = [], [], [], []
    for b in loader:
        with torch.amp.autocast('cuda', enabled=cfg.USE_AMP):
            feats.append(model.extract_embedding(b['image'].to(device), alt_idx=None).cpu())
        pids.append(b['pid'])
        cams.append(b['cam_id'])
        is_aerials.append(b['is_aerial'])
    return (torch.cat(feats), torch.cat(pids).numpy(),
            torch.cat(cams).numpy(), torch.cat(is_aerials).numpy())


def _reid_metrics(qf, qpid, qcam, gf, gpid, gcam):
    """Standard CMC + mAP with same-pid same-cam junk filtering."""
    sim = (qf @ gf.T).numpy()
    N = qf.shape[0]
    cmc = np.zeros(min(50, gf.shape[0]))
    aps = []
    for i in range(N):
        order = np.argsort(-sim[i])
        keep = ~((gpid[order] == qpid[i]) & (gcam[order] == qcam[i]))
        order = order[keep]
        match = (gpid[order] == qpid[i]).astype(np.int32)
        if match.sum() == 0:
            continue
        cmc_i = match.cumsum()
        cmc_i[cmc_i > 1] = 1
        cmc[:len(cmc_i)] += cmc_i[:len(cmc)]
        rel = match
        prec = rel.cumsum() / np.arange(1, len(rel) + 1)
        ap = (prec * rel).sum() / rel.sum()
        aps.append(ap)
    n = max(len(aps), 1)
    return {
        'R@1': cmc[0] / n * 100,
        'R@5': cmc[4] / n * 100 if len(cmc) > 4 else 0.0,
        'R@10': cmc[9] / n * 100 if len(cmc) > 9 else 0.0,
        'mAP': float(np.mean(aps) * 100) if aps else 0.0,
        'n': n,
    }


@torch.no_grad()
def evaluate(model, query_dataset: CARGOEvalDataset,
              gallery_dataset: CARGOEvalDataset, device, cfg=CFG):
    """Run the 4 official CARGO protocols on a (query, gallery) pair."""
    model.eval()
    qf, qpid, qcam, qis_a = _embed_loader(model, query_dataset, device, cfg)
    gf, gpid, gcam, gis_a = _embed_loader(model, gallery_dataset, device, cfg)

    out = {}
    # ALL: full data, original camid.
    out['ALL'] = _reid_metrics(qf, qpid, qcam, gf, gpid, gcam)
    # GG: ground only.
    qm = qis_a == 0; gm = gis_a == 0
    if qm.any() and gm.any():
        out['GG'] = _reid_metrics(qf[qm], qpid[qm], qcam[qm],
                                    gf[gm], gpid[gm], gcam[gm])
    # AA: aerial only.
    qm = qis_a == 1; gm = gis_a == 1
    if qm.any() and gm.any():
        out['AA'] = _reid_metrics(qf[qm], qpid[qm], qcam[qm],
                                    gf[gm], gpid[gm], gcam[gm])
    # AG: relabel cams to {Aerial:0, Ground:1} -- junk now removes same-domain.
    qcam_ag = (1 - qis_a)  # aerial=0 -> 1? No: we want junk = same pid AND same domain.
    qcam_ag = qis_a  # use aerial-flag as the "cam" identifier (0/1).
    gcam_ag = gis_a
    out['AG'] = _reid_metrics(qf, qpid, qcam_ag, gf, gpid, gcam_ag)

    for name, m in out.items():
        print(f"  [CARGO {name:>3s}] R@1 {m['R@1']:6.2f}  R@5 {m['R@5']:6.2f}"
              f"  R@10 {m['R@10']:6.2f}  mAP {m['mAP']:6.2f}  ({m['n']})")
    return out
