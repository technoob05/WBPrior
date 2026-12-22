"""SBIR training loop for FSCOCO + SketchyCOCO.

Each batch is a (sketch, photo) pair (+ optional edge_map for SketchyCOCO).
Both views go through the SAME WBPriorModel backbone -- the only thing the
loss does differently is wire sketch and photo into the contrastive loss
instead of drone/satellite.

No teacher distillation, no EMA, no altitude metadata at inference (already
mean-FiLM via alt_idx=None).
"""
from collections import defaultdict

import torch
from tqdm import tqdm

from ..config import CFG


def train_one_epoch_sbir(model, loader, sbir_loss, optimizer, scaler,
                          device, epoch: int, cfg=CFG):
    model.train()
    total_sum = 0.0
    n = 0
    loss_sums = defaultdict(float)

    for batch in tqdm(loader, desc=f'Ep{epoch:3d}', leave=False):
        sketch = batch['sketch'].to(device)
        photo = batch['image'].to(device)
        edge = batch.get('edge')
        if edge is not None:
            edge = edge.to(device)

        optimizer.zero_grad()
        with torch.amp.autocast('cuda', enabled=cfg.USE_AMP):
            sk_emb = model.extract_embedding(sketch, alt_idx=None)
            ph_emb = model.extract_embedding(photo, alt_idx=None)
            edge_emb = model.extract_embedding(edge, alt_idx=None) if edge is not None else None
            loss, ld = sbir_loss(sk_emb, ph_emb, edge_emb=edge_emb)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()

        total_sum += float(loss.item())
        n += 1
        for k, v in ld.items():
            loss_sums[k] += v

    return total_sum / max(n, 1), {k: v / max(n, 1) for k, v in loss_sums.items()}
