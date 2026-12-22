"""FSCOCO sketch-photo retrieval evaluator (instance-level SBIR).

Reports both directions:
    S2I: sketch query  -> photo gallery
    I2S: photo query   -> sketch gallery
on R@1 / R@5 / R@10. AP is degenerate (one positive per query) so we report
R@k only.
"""
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from ..config import CFG


def _eval_transform(sz: int):
    return transforms.Compose([
        transforms.Resize((sz, sz), interpolation=InterpolationMode.LANCZOS),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


class _ListDS(Dataset):
    def __init__(self, paths, labels, tf):
        self.paths = paths
        self.labels = labels
        self.tf = tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            img = Image.open(self.paths[i]).convert("RGB")
        except Exception:
            img = Image.new("RGB", (CFG.IMG_SIZE, CFG.IMG_SIZE), (255, 255, 255))
        return {"img": self.tf(img), "lbl": self.labels[i]}


@torch.no_grad()
def _embed(model, paths, labels, device, cfg=CFG):
    tf = _eval_transform(cfg.IMG_SIZE)
    loader = DataLoader(_ListDS(paths, labels, tf),
                        batch_size=cfg.EVAL_BATCH_SIZE,
                        num_workers=cfg.EVAL_NUM_WORKERS, pin_memory=True)
    feats, lbls = [], []
    for b in loader:
        with torch.amp.autocast('cuda', enabled=cfg.USE_AMP):
            feats.append(model.extract_embedding(b['img'].to(device), alt_idx=None).cpu())
        lbls.append(b['lbl'])
    return torch.cat(feats), torch.cat(lbls)


def _recall_at_k(qf, ql, gf, gl, ks=(1, 5, 10)):
    sim = qf @ gf.T
    _, rank = sim.sort(1, descending=True)
    N = qf.size(0)
    hits = {k: 0 for k in ks}
    for i in range(N):
        m = torch.where(gl[rank[i]] == ql[i])[0]
        if len(m) == 0:
            continue
        f = m[0].item()
        for k in ks:
            if f < k:
                hits[k] += 1
    return {f'R@{k}': hits[k] / N * 100 for k in ks}


@torch.no_grad()
def evaluate(model, val_dataset, device, cfg=CFG):
    """`val_dataset` is an FSCOCODataset (mode='val_normal' or 'val_unseen')."""
    model.eval()
    sketch_paths = [s["sketch_path"] for s in val_dataset.samples]
    photo_paths = [s["image_path"] for s in val_dataset.samples]
    labels = [s["label"] for s in val_dataset.samples]

    sf, sl = _embed(model, sketch_paths, labels, device, cfg)
    pf, pl = _embed(model, photo_paths, labels, device, cfg)

    s2i = _recall_at_k(sf, sl, pf, pl)
    i2s = _recall_at_k(pf, pl, sf, sl)
    print(f"  [FSCOCO]  S->I  R@1 {s2i['R@1']:.2f}  R@5 {s2i['R@5']:.2f}  R@10 {s2i['R@10']:.2f}")
    print(f"            I->S  R@1 {i2s['R@1']:.2f}  R@5 {i2s['R@5']:.2f}  R@10 {i2s['R@10']:.2f}")
    return {'S2I': s2i, 'I2S': i2s}
