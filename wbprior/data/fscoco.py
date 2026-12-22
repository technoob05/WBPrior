"""FSCOCO sketch-photo dataset.

Protocol:
    raster_sketches/<user>/<id>.jpg     -- one freehand sketch per image
    images/<user>/<id>.jpg              -- paired photo
    val_normal.txt                      -- 2999 IDs (default split)
    val_unseen_user.txt                 -- ~1000 IDs reserved for the
                                            generalisation-to-unseen-user split
Train split = all IDs minus (val_normal + val_unseen_user).

Each item: instance-level SBIR pair. Per-sample integer label = sample index
(used by InfoNCE; one positive per pair).
"""
import os

from PIL import Image
from torch.utils.data import Dataset

from ..config import CFG


class FSCOCODataset(Dataset):
    def __init__(self, root: str, mode: str = "train",
                 sketch_transform=None, photo_transform=None,
                 exclude_ids=None):
        self.root = root
        self.mode = mode
        self.sketch_transform = sketch_transform
        self.photo_transform = photo_transform
        self.sketch_dir = os.path.join(root, "raster_sketches")
        self.image_dir = os.path.join(root, "images")

        normal_ids, unseen_ids = set(), set()
        for fname, target in [("val_normal.txt", normal_ids),
                              ("val_unseen_user.txt", unseen_ids)]:
            txt = os.path.join(root, fname)
            if os.path.exists(txt):
                with open(txt) as f:
                    target.update(line.strip() for line in f if line.strip())
        exclude = exclude_ids if exclude_ids is not None else (normal_ids | unseen_ids)

        self.samples = []
        for user_id in range(1, 101):
            s_dir = os.path.join(self.sketch_dir, str(user_id))
            i_dir = os.path.join(self.image_dir, str(user_id))
            if not (os.path.isdir(s_dir) and os.path.isdir(i_dir)):
                continue
            for fname in sorted(os.listdir(s_dir)):
                if not fname.endswith('.jpg'):
                    continue
                img_id = fname.split('.')[0]
                in_normal = img_id in normal_ids
                in_unseen = img_id in unseen_ids
                ok = ((mode == "train" and img_id not in exclude)
                      or (mode == "val_normal" and in_normal)
                      or (mode == "val_unseen" and in_unseen))
                if ok:
                    self.samples.append({
                        "sketch_path": os.path.join(s_dir, fname),
                        "image_path": os.path.join(i_dir, fname),
                        "img_id": img_id,
                    })
        self.samples.sort(key=lambda x: x["sketch_path"])
        for idx, s in enumerate(self.samples):
            s["label"] = idx
        print(f"  [FSCOCO {mode}] {len(self.samples)} pairs")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        try:
            sk = Image.open(s["sketch_path"]).convert("RGB")
            im = Image.open(s["image_path"]).convert("RGB")
        except Exception:
            sz = CFG.IMG_SIZE
            sk = Image.new("RGB", (sz, sz), (255, 255, 255))
            im = Image.new("RGB", (sz, sz), (128, 128, 128))
        if self.sketch_transform:
            sk = self.sketch_transform(sk)
        if self.photo_transform:
            im = self.photo_transform(im)
        return {"sketch": sk, "image": im, "label": s["label"]}

