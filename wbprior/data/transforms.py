"""Shared image transforms for WBPrior datasets.

DiscreteRotation: DenseUAV-only (satellite tiles cropped at arbitrary basemap
orientations). SUES-200 / Uni-1652 use canonical orientations.

AspectPreservingPad: CARGO uses tall person crops -- pad to square instead of
stretching, then random-crop. Edge / sketch transforms live with their dataset.
"""
import random

from PIL import Image
from torchvision import transforms

from ..config import CFG

_IM_MEAN = [0.485, 0.456, 0.406]
_IM_STD = [0.229, 0.224, 0.225]


class DiscreteRotation:
    def __init__(self, choices=(0, 90, 180, 270)):
        self.choices = choices

    def __call__(self, img):
        a = random.choice(self.choices)
        if a == 0:
            return img
        return transforms.functional.rotate(img, a)


class AspectPreservingPad:
    """Resize the longer side to `target_size` then pad to square."""

    def __init__(self, target_size: int, fill=(0, 0, 0)):
        self.target_size = target_size
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        scale = self.target_size / max(w, h)
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        img_r = img.resize((nw, nh), Image.LANCZOS)
        canvas = Image.new("RGB", (self.target_size, self.target_size), self.fill)
        canvas.paste(img_r, ((self.target_size - nw) // 2, (self.target_size - nh) // 2))
        return canvas


def get_drone_transforms(mode: str = "train", img_size: int = None,
                         use_rotation: bool = False):
    sz = img_size or CFG.IMG_SIZE
    if mode == "train":
        ops = [transforms.Resize((sz, sz))]
        if use_rotation:
            ops.append(DiscreteRotation((0, 90, 180, 270)))
        ops += [
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomResizedCrop(sz, scale=(0.8, 1.0)),
            transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
            transforms.RandomGrayscale(p=0.02),
            transforms.ToTensor(),
            transforms.Normalize(_IM_MEAN, _IM_STD),
            transforms.RandomErasing(p=0.1, scale=(0.02, 0.15)),
        ]
        return transforms.Compose(ops)
    return transforms.Compose([
        transforms.Resize((sz, sz)),
        transforms.ToTensor(),
        transforms.Normalize(_IM_MEAN, _IM_STD),
    ])


def get_sat_transforms(mode: str = "train", img_size: int = None,
                       use_rotation: bool = False):
    sz = img_size or CFG.IMG_SIZE
    if mode == "train":
        ops = [
            transforms.Resize((sz, sz)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomVerticalFlip(0.5),
        ]
        if use_rotation:
            ops.append(DiscreteRotation((0, 90, 180, 270)))
        ops += [
            transforms.RandomResizedCrop(sz, scale=(0.8, 1.0)),
            transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
            transforms.RandomGrayscale(p=0.02),
            transforms.ToTensor(),
            transforms.Normalize(_IM_MEAN, _IM_STD),
            transforms.RandomErasing(p=0.1, scale=(0.02, 0.15)),
        ]
        return transforms.Compose(ops)
    return transforms.Compose([
        transforms.Resize((sz, sz)),
        transforms.ToTensor(),
        transforms.Normalize(_IM_MEAN, _IM_STD),
    ])

