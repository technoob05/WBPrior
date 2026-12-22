"""SketchyCOCO Scene-level SBIR evaluator.

Same instance-level recall protocol as FSCOCO, on the 542-pair val split.
Edge map (auxiliary) is consumed only at training time.
"""
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from ..config import CFG
from ..data.sketchy_coco import build_sketch_transform, build_photo_transform


class _SkListDS(Dataset):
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
def _embed(model, paths, labels, tf, device, cfg=CFG):
    loader = DataLoader(_SkListDS(paths, labels, tf),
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
    """`val_dataset` is a SketchyCocoSceneDataset(split='val')."""
    model.eval()
    sketch_paths = [s["sketch_path"] for s in val_dataset.samples]
    photo_paths = [s["image_path"] for s in val_dataset.samples]
    labels = [s["label"] for s in val_dataset.samples]

    sk_tf = build_sketch_transform(is_train=False)
    ph_tf = build_photo_transform(is_train=False)
    sf, sl = _embed(model, sketch_paths, labels, sk_tf, device, cfg)
    pf, pl = _embed(model, photo_paths, labels, ph_tf, device, cfg)
    s2i = _recall_at_k(sf, sl, pf, pl)
    i2s = _recall_at_k(pf, pl, sf, sl)
    print(f"  [SketchyCOCO]  S->I  R@1 {s2i['R@1']:.2f}  R@5 {s2i['R@5']:.2f}  R@10 {s2i['R@10']:.2f}")
    print(f"                 I->S  R@1 {i2s['R@1']:.2f}  R@5 {i2s['R@5']:.2f}  R@10 {i2s['R@10']:.2f}")
    return {'S2I': s2i, 'I2S': i2s}
