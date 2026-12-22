"""SketchyCOCO Scene-level SBIR dataset (paper-canonical exp5: 11265/542).

Folder split (NOT class-filtered):
    Scene/Sketch/paper_version/trainInTrain/<stem>.png   -- 11,265 train sketches
    Scene/Sketch/paper_version/val/<stem>.png            -- 542 val sketches
    Scene/GT/trainInTrain/<stem>.{png,jpg,jpeg}          -- paired photos
    Scene/GT/val/<stem>.{png,jpg,jpeg}

Each item: (sketch, photo, edge_map) triplet for the sk<->edge<->photo NCE
training paradigm. Edge map = inverted Canny on the photo (white bg, black
strokes), enabling the auxiliary edge-as-pseudo-sketch positive.
"""
import os
import random

import numpy as np
from PIL import Image, ImageFilter
from torch.utils.data import Dataset
from torchvision import transforms

from ..config import CFG
from .transforms import AspectPreservingPad

try:
    import cv2  # type: ignore
    _HAVE_CV2 = True
except ImportError:
    _HAVE_CV2 = False

_IMG_EXTS = (".png", ".jpg", ".jpeg")
EDGE_CANNY_LOW_RANGE = (50, 100)
EDGE_CANNY_HIGH_RANGE = (150, 200)


def _find_gt_file(gt_dir: str, stem: str):
    for ext in _IMG_EXTS:
        p = os.path.join(gt_dir, stem + ext)
        if os.path.isfile(p):
            return p
    return None


def photo_to_edge_map(pil_img: Image.Image, randomize: bool = False) -> Image.Image:
    """Inverted Canny edge map -- white background, black strokes."""
    if _HAVE_CV2:
        gray = np.array(pil_img.convert("L"))
        if randomize:
            low = random.randint(*EDGE_CANNY_LOW_RANGE)
            high = random.randint(*EDGE_CANNY_HIGH_RANGE)
        else:
            low, high = EDGE_CANNY_LOW_RANGE[0], EDGE_CANNY_HIGH_RANGE[1]
        edges = cv2.Canny(gray, low, high)
        edges = cv2.dilate(edges, np.ones((2, 2), np.uint8), iterations=1)
        return Image.fromarray(255 - edges).convert("RGB")
    edge = pil_img.convert("L").filter(ImageFilter.FIND_EDGES)
    return Image.fromarray(255 - np.array(edge)).convert("RGB")


def build_sketch_transform(is_train: bool):
    sz = CFG.IMG_SIZE
    aug = [AspectPreservingPad(sz, fill=(255, 255, 255))]
    if is_train:
        aug.extend([
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomAffine(degrees=8, translate=(0.04, 0.04),
                                     scale=(0.92, 1.08), fill=255),
        ])
    aug.extend([transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225])])
    return transforms.Compose(aug)


def build_photo_transform(is_train: bool, color_jitter: float = 0.2):
    sz = CFG.IMG_SIZE
    aug = [AspectPreservingPad(sz, fill=(0, 0, 0))]
    if is_train:
        aug.extend([
            transforms.RandomHorizontalFlip(0.5),
            transforms.ColorJitter(color_jitter, color_jitter, color_jitter, 0.05),
            transforms.RandomGrayscale(0.1),
        ])
    aug.extend([transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225])])
    return transforms.Compose(aug)


def build_edge_transform(is_train: bool):
    sz = CFG.IMG_SIZE
    aug = [AspectPreservingPad(sz, fill=(255, 255, 255))]
    if is_train:
        aug.append(transforms.RandomHorizontalFlip(0.5))
    aug.extend([transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225])])
    return transforms.Compose(aug)


class SketchyCocoSceneDataset(Dataset):
    """Returns (sketch, photo, edge_map) triplets."""

    def __init__(self, root: str, split: str = "trainInTrain"):
        sketch_root = os.path.join(root, "Scene", "Sketch", "paper_version", split)
        gt_root = os.path.join(root, "Scene", "GT", split)
        if not (os.path.isdir(sketch_root) and os.path.isdir(gt_root)):
            raise FileNotFoundError(f"Missing Scene split:\n  {sketch_root}\n  {gt_root}")
        self.samples = []
        for fname in sorted(os.listdir(sketch_root)):
            if not fname.lower().endswith(_IMG_EXTS):
                continue
            stem = os.path.splitext(fname)[0]
            gp = _find_gt_file(gt_root, stem)
            if gp is not None:
                self.samples.append({"sketch_path": os.path.join(sketch_root, fname),
                                     "image_path": gp, "image_id": stem})
        for idx, s in enumerate(self.samples):
            s["label"] = idx
        self.is_train = (split == "trainInTrain")
        self.sketch_tf = build_sketch_transform(self.is_train)
        self.photo_tf = build_photo_transform(self.is_train)
        self.edge_tf = build_edge_transform(self.is_train)
        print(f"  [SketchyCOCO {split}] {len(self.samples)} pairs")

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
        edge = photo_to_edge_map(im, randomize=self.is_train)
        return {"sketch": self.sketch_tf(sk), "image": self.photo_tf(im),
                "edge": self.edge_tf(edge), "label": s["label"]}

