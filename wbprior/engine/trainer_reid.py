"""CARGO Re-ID training loop (aerial-ground person retrieval).

Each pid_label samples one aerial + one ground image. PK sampler returns
P*K indices; collate fn batches them so we get aligned (aerial, ground, pid)
triplets. Both views share the WBPriorModel backbone; the BN-Neck classifier
inside ReIDLoss owns the per-pid weights.

No teacher / EMA / altitude. Standard Re-ID warm-up + cosine LR schedule
already comes from the shared trainer's `cosine_lr`.
"""
from collections import defaultdict

import torch
from tqdm import tqdm

from ..config import CFG


def train_one_epoch_reid(model, loader, reid_loss, optimizer, scaler,
                          device, epoch: int, cfg=CFG):
    model.train()
    total_sum = 0.0
    n = 0
    loss_sums = defaultdict(float)

    for batch in tqdm(loader, desc=f'Ep{epoch:3d}', leave=False):
        aerial = batch['aerial'].to(device)
        ground = batch['ground'].to(device)
        pid_labels = batch['pid_label'].to(device)

        optimizer.zero_grad()
        with torch.amp.autocast('cuda', enabled=cfg.USE_AMP):
            a_emb = model.extract_embedding(aerial, alt_idx=None)
            g_emb = model.extract_embedding(ground, alt_idx=None)
            loss, ld = reid_loss(a_emb, g_emb, pid_labels)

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
