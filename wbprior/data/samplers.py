"""PK / hard-PK samplers + hard-negative miner.

PK sampler: P classes x K samples per batch. Hard-PK augments each batch with
top-K hard negatives mined from current embeddings every MINE_INTERVAL epochs.
"""
import random
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional as F
from PIL import Image

from ..config import CFG
from .transforms import get_drone_transforms


class HardNegativeMiner:
    def __init__(self, dataset, model, device, top_k: int = 10):
        self.dataset = dataset
        self.model = model
        self.device = device
        self.top_k = top_k
        self.hard_negatives = {}

    @torch.no_grad()
    def mine(self):
        self.model.eval()
        tf = get_drone_transforms("test")
        all_embs, all_labels = [], []

        def load(sample):
            try:
                return tf(Image.open(sample[0]).convert('RGB'))
            except Exception:
                return None

        bs = CFG.EVAL_BATCH_SIZE
        samples = self.dataset.samples
        with ThreadPoolExecutor(max_workers=max(CFG.EVAL_NUM_WORKERS, 1)) as pool:
            for i in range(0, len(samples), bs):
                chunk = samples[i:i + bs]
                imgs = list(pool.map(load, chunk))
                keep = [(im, s) for im, s in zip(imgs, chunk) if im is not None]
                if not keep:
                    continue
                batch = torch.stack([im for im, _ in keep]).to(self.device)
                alt_idx_t = torch.tensor([CFG.ALT_TO_IDX.get(s[3], 1) for _, s in keep],
                                         device=self.device)
                all_embs.append(self.model.extract_embedding(batch, alt_idx=alt_idx_t).cpu())
                all_labels.extend(s[2] for _, s in keep)
        if not all_embs:
            return
        all_embs = torch.cat(all_embs)
        all_labels = torch.tensor(all_labels)
        self.hard_negatives = {}
        for lbl in all_labels.unique():
            lbl = lbl.item()
            pos_mask = (all_labels == lbl)
            neg_mask = ~pos_mask
            if pos_mask.sum() == 0 or neg_mask.sum() == 0:
                continue
            class_emb = F.normalize(all_embs[pos_mask].mean(0, keepdim=True), dim=-1)
            neg_embs = F.normalize(all_embs[neg_mask], dim=-1)
            sim = (class_emb @ neg_embs.T).squeeze(0)
            k = min(self.top_k, sim.size(0))
            _, topk_idx = sim.topk(k)
            neg_indices = torch.where(neg_mask)[0]
            self.hard_negatives[lbl] = neg_indices[topk_idx].tolist()
        print(f"  [HardMiner] Mined for {len(self.hard_negatives)} classes (top-{self.top_k})")
        self.model.train()


class PKSampler:
    def __init__(self, ds, p: int, k: int):
        self.ds = ds
        self.p = p
        self.k = k
        self.labels = list(ds.drone_by_label.keys())

    def __iter__(self):
        labels = self.labels.copy()
        random.shuffle(labels)
        batch = []
        for l in labels:
            idx = self.ds.drone_by_label[l]
            if len(idx) < self.k:
                pool = (idx * (self.k // len(idx) + 1))[:self.k]
            else:
                pool = random.sample(idx, self.k)
            batch.extend(pool)
            if len(batch) >= self.p * self.k:
                yield batch[:self.p * self.k]
                batch = batch[self.p * self.k:]

    def __len__(self):
        return len(self.labels) // self.p


class HardPKSampler:
    def __init__(self, ds, p: int, k: int, miner=None, hard_ratio: float = 0.3):
        self.ds = ds
        self.p = p
        self.k = k
        self.labels = list(ds.drone_by_label.keys())
        self.miner = miner
        self.hard_ratio = hard_ratio

    def __iter__(self):
        labels = self.labels.copy()
        random.shuffle(labels)
        batch = []
        has_hard = (self.miner is not None and len(self.miner.hard_negatives) > 0)
        for l in labels:
            idx = self.ds.drone_by_label[l]
            if len(idx) < self.k:
                pool = (idx * (self.k // len(idx) + 1))[:self.k]
            else:
                pool = random.sample(idx, self.k)
            batch.extend(pool)
            if has_hard and l in self.miner.hard_negatives and random.random() < self.hard_ratio:
                hard_indices = self.miner.hard_negatives[l]
                batch.extend(random.sample(hard_indices, min(self.k, len(hard_indices))))
            if len(batch) >= self.p * self.k:
                yield batch[:self.p * self.k]
                batch = batch[self.p * self.k:]

    def __len__(self):
        return len(self.labels) // self.p

