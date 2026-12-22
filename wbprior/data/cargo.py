"""CARGO (VDT-AGPReID) aerial-ground person Re-ID.

Conventions (from CARGO README):
- Filename: `Cam{cam_id}_{condition}_{pid}_{frame_id}.jpg`
- AERIAL_CAMS: 1..5; GROUND_CAMS: 6..13.
- Train: cross-pair (one aerial + one ground per pid_label) for cross-domain
  alignment. PK sampler P=32 K=4 -> 128 pairs (256 images/batch).
- Eval protocols (`evaluate_cargo` in the engine):
    ALL: all-vs-all, original camid (0..12).
    GG : ground-only (cams 6..13).
    AA : aerial-only (cams 1..5).
    AG : ALL data, camid relabelled to {Aerial:0, Ground:1} -- forces cross-domain.

Train transforms: ground gets +RandomPerspective (~30 deg) to match the larger
viewpoint shift in the AG protocol; aerial stays canonical.
"""
import os
import random
from typing import List, Sequence

from PIL import Image
from torch.utils.data import Dataset, Sampler
from torchvision import transforms

from ..config import CFG
from .transforms import AspectPreservingPad

GROUND_CAMS_DEFAULT = (6, 7, 8, 9, 10, 11, 12, 13)


def _parse_cargo_filename(path: str):
    stem = os.path.splitext(os.path.basename(path))[0]
    parts = stem.split("_")
    cam_id = int(parts[0][3:])
    condition = parts[1]
    pid = int(parts[2])
    frame_id = int(parts[3])
    return cam_id, condition, pid, frame_id


def _find_all_jpg(root: str) -> List[str]:
    out = []
    for dirpath, _, fnames in os.walk(root):
        for fname in fnames:
            if fname.lower().endswith(".jpg"):
                out.append(os.path.join(dirpath, fname))
    return sorted(out)


def build_aerial_transform(img_size: int = None):
    sz = img_size or CFG.IMG_SIZE
    return transforms.Compose([
        AspectPreservingPad(sz),
        transforms.Pad(10),
        transforms.RandomCrop(sz),
        transforms.RandomHorizontalFlip(0.5),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.5, scale=(0.02, 0.4)),
    ])


def build_ground_transform(img_size: int = None):
    sz = img_size or CFG.IMG_SIZE
    return transforms.Compose([
        AspectPreservingPad(sz),
        transforms.Pad(10),
        transforms.RandomCrop(sz),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomPerspective(distortion_scale=0.3, p=0.5),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.5, scale=(0.02, 0.4)),
    ])


def build_eval_transform(img_size: int = None):
    sz = img_size or CFG.IMG_SIZE
    return transforms.Compose([
        AspectPreservingPad(sz),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


class CARGOTrainPairDataset(Dataset):
    """Yields one aerial + one ground image per pid_label for cross-domain pairs."""

    def __init__(self, train_root: str,
                 aerial_cams: Sequence[int] = None,
                 aerial_transform=None, ground_transform=None):
        aerial_cams = set(aerial_cams or CFG.CARGO_AERIAL_CAMS)
        train_dir = (os.path.join(train_root, "train")
                     if os.path.isdir(os.path.join(train_root, "train"))
                     else train_root)
        all_paths = _find_all_jpg(train_dir)
        self.pid_to_aerial: dict = {}
        self.pid_to_ground: dict = {}
        self.pid_to_all: dict = {}
        for p in all_paths:
            try:
                cam_id, _, pid, _ = _parse_cargo_filename(p)
            except (IndexError, ValueError):
                continue
            self.pid_to_all.setdefault(pid, []).append(p)
            if cam_id in aerial_cams:
                self.pid_to_aerial.setdefault(pid, []).append(p)
            else:
                self.pid_to_ground.setdefault(pid, []).append(p)
        self.pid_list = sorted(self.pid_to_all.keys())
        self.num_ids = len(self.pid_list)
        self.aerial_tf = aerial_transform or build_aerial_transform()
        self.ground_tf = ground_transform or build_ground_transform()
        n_a = sum(len(v) for v in self.pid_to_aerial.values())
        n_g = sum(len(v) for v in self.pid_to_ground.values())
        print(f"  [CARGO train] {self.num_ids} IDs | aerial={n_a} ground={n_g} total={len(all_paths)}")

    def __len__(self):
        return self.num_ids

    def __getitem__(self, pid_label: int):
        pid = self.pid_list[pid_label]
        a_paths = self.pid_to_aerial.get(pid) or self.pid_to_all[pid]
        g_paths = self.pid_to_ground.get(pid) or self.pid_to_all[pid]
        try:
            a_img = Image.open(random.choice(a_paths)).convert("RGB")
        except Exception:
            a_img = Image.new("RGB", (CFG.IMG_SIZE, CFG.IMG_SIZE), (128, 128, 128))
        try:
            g_img = Image.open(random.choice(g_paths)).convert("RGB")
        except Exception:
            g_img = Image.new("RGB", (CFG.IMG_SIZE, CFG.IMG_SIZE), (64, 64, 64))
        return {"aerial": self.aerial_tf(a_img), "ground": self.ground_tf(g_img),
                "pid_label": pid_label}


class CARGOEvalDataset(Dataset):
    """Returns image + (pid, cam_id, is_aerial) metadata for the 4 eval protocols."""

    def __init__(self, root: str, split: str,
                 aerial_cams: Sequence[int] = None,
                 transform=None):
        aerial_cams = set(aerial_cams or CFG.CARGO_AERIAL_CAMS)
        all_paths = _find_all_jpg(os.path.join(root, split))
        self.samples = []
        for p in all_paths:
            try:
                cam_id, condition, pid, _ = _parse_cargo_filename(p)
                self.samples.append({"path": p, "pid": pid, "cam_id": cam_id,
                                     "condition": condition,
                                     "is_aerial": int(cam_id in aerial_cams)})
            except (IndexError, ValueError):
                continue
        self.tf = transform or build_eval_transform()
        print(f"  [CARGO {split}] {len(self.samples)} images")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        try:
            img = Image.open(s["path"]).convert("RGB")
        except Exception:
            img = Image.new("RGB", (CFG.IMG_SIZE, CFG.IMG_SIZE), (128, 128, 128))
        return {"image": self.tf(img), "pid": s["pid"], "cam_id": s["cam_id"],
                "is_aerial": s["is_aerial"]}


class PKSampler(Sampler):
    """Index-level PK sampler for CARGOTrainPairDataset (each index = one pid)."""

    def __init__(self, num_ids: int, P: int, K: int, num_batches: int = None):
        self.num_ids = num_ids
        self.P = P
        self.K = K
        self.num_batches = num_batches if num_batches is not None else max(1, num_ids // P)

    def __len__(self):
        return self.num_batches * self.P * self.K

    def __iter__(self):
        indices = []
        for _ in range(self.num_batches):
            pids = random.sample(range(self.num_ids), min(self.P, self.num_ids))
            for pid in pids:
                indices.extend([pid] * self.K)
        return iter(indices)

