"""Corruption-Geo benchmark (Hendrycks ImageNet-C convention).

10 conditions = clean + 9 corrupted at severity 5:
    Sensor   (4): gaussian_noise, shot_noise, speckle_noise, iso_noise
    Optical  (3): defocus_blur,   motion_blur, pixelate
    Geometric(2): perspective,    rotation (continuous +/-30 deg)

Train stays CLEAN; corruptions applied test-time only. Augmenters are PIL ->
PIL so they slot in before any test transform pipeline. Pure PIL + numpy +
opencv.

Severity-5 endpoints below match the paper's calibration (each condition
drops IBN-Net50-a R@1 by >= 20pp on geometric/sensor groups).
"""
import json
import math
from numbers import Real

import numpy as np
from PIL import Image

try:
    import cv2  # type: ignore
except ImportError as e:
    raise ImportError(
        "Corruption-Geo augmenters require opencv-python. "
        "Install with: pip install opencv-python"
    ) from e


CORRUPTION_CONDITIONS = [
    "normal",
    "gaussian_noise", "shot_noise", "speckle_noise", "iso_noise",
    "defocus_blur", "motion_blur", "pixelate",
    "perspective", "rotation",
]
GROUPS = {
    "sensor":    ("gaussian_noise", "shot_noise", "speckle_noise", "iso_noise"),
    "optical":   ("defocus_blur", "motion_blur", "pixelate"),
    "geometric": ("perspective", "rotation"),
}


def _pil_to_np(img):
    return np.array(img.convert('RGB'))


def _np_to_pil(arr):
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


# Severity 5 is the calibrated endpoint used throughout the paper.  Lower
# severities scale each corruption's strength parameter linearly toward the
# identity, t = severity / 5; at t = 1 every constant equals the endpoint.
def _lerp(endpoint, identity, t):
    return identity + (endpoint - identity) * t


# - A. Sensor noise -
def _gaussian_noise(img, t):
    arr = _pil_to_np(img).astype(np.float32) / 255.0
    arr = arr + np.random.default_rng(11).normal(0, 0.38 * t, arr.shape).astype(np.float32)
    return _np_to_pil(np.clip(arr, 0, 1) * 255.0)


def _shot_noise(img, t):
    rng = np.random.default_rng(12)
    arr = _pil_to_np(img).astype(np.float32) / 255.0
    lam = 15.0 / t
    arr = rng.poisson(arr * lam) / lam
    return _np_to_pil(np.clip(arr, 0, 1) * 255.0)


def _speckle_noise(img, t):
    rng = np.random.default_rng(13)
    arr = _pil_to_np(img).astype(np.float32) / 255.0
    arr = arr + arr * rng.normal(0, 0.35 * t, arr.shape).astype(np.float32)
    return _np_to_pil(np.clip(arr, 0, 1) * 255.0)


def _iso_noise(img, t):
    rng = np.random.default_rng(14)
    arr = _pil_to_np(img).astype(np.float32) / 255.0
    arr = arr * (0.55 if t == 1.0 else _lerp(0.55, 1.0, t))
    luma = rng.normal(0, 0.10 * t, arr.shape[:2]).astype(np.float32)[:, :, None]
    chroma = rng.normal(0, 0.18 * t, arr.shape).astype(np.float32)
    arr = arr + luma + chroma
    return _np_to_pil(np.clip(arr, 0, 1) * 255.0)


# - B. Optical / blur / compression -
def _defocus_blur(img, t):
    arr = _pil_to_np(img).astype(np.float32)
    r = max(1, int(round(10 * t)))
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    kernel = ((x * x + y * y) <= r * r).astype(np.float32)
    kernel = cv2.GaussianBlur(kernel, (3, 3), 0.5)
    kernel /= kernel.sum()
    return _np_to_pil(cv2.filter2D(arr, -1, kernel))


def _motion_blur(img, t):
    rng = np.random.default_rng(15)
    angle = float(rng.uniform(0, 360))
    k = max(3, int(round(26 * t)))
    kernel = np.zeros((k, k), dtype=np.float32)
    cx = k // 2
    for i in range(k):
        x = int(cx + (i - cx) * np.cos(np.radians(angle)))
        y = int(cx + (i - cx) * np.sin(np.radians(angle)))
        if 0 <= x < k and 0 <= y < k:
            kernel[y, x] = 1.0
    if kernel.sum() == 0:
        kernel[cx, :] = 1.0
    kernel /= kernel.sum()
    return _np_to_pil(cv2.filter2D(_pil_to_np(img), -1, kernel))


def _pixelate(img, t):
    w, h = img.size
    f = 0.15 if t == 1.0 else _lerp(0.15, 1.0, t)
    nw, nh = max(1, int(w * f)), max(1, int(h * f))
    return img.resize((nw, nh), Image.BOX).resize((w, h), Image.NEAREST)


# - C. Geometric -
def _perspective(img, t):
    rng = np.random.default_rng(21)
    arr = _pil_to_np(img)
    h, w = arr.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    jitter = rng.uniform(-0.40, 0.40, (4, 2)).astype(np.float32) * np.float32([w, h])
    if t != 1.0:
        jitter = jitter * np.float32(t)
    dst = src + jitter
    M = cv2.getPerspectiveTransform(src, dst)
    return _np_to_pil(cv2.warpPerspective(arr, M, (w, h),
                                            borderMode=cv2.BORDER_REFLECT))


def _rotation(img, t):
    rng = np.random.default_rng(22)
    angle = float(rng.uniform(-30, 30)) * t
    return img.rotate(angle, resample=Image.BILINEAR, fillcolor=(0, 0, 0))


_CORRUPTION_FNS = [
    _gaussian_noise, _shot_noise, _speckle_noise, _iso_noise,
    _defocus_blur, _motion_blur, _pixelate,
    _perspective, _rotation,
]


def _at(fn, t):
    def aug(img):
        return fn(img, t)
    aug.__name__ = f"aug{fn.__name__}"
    return aug


aug_gaussian_noise, aug_shot_noise, aug_speckle_noise, aug_iso_noise,     aug_defocus_blur, aug_motion_blur, aug_pixelate,     aug_perspective, aug_rotation = [_at(fn, 1.0) for fn in _CORRUPTION_FNS]


def build_corruption_augmenters(severity: int = 5):
    """Returns 10 callables aligned with CORRUPTION_CONDITIONS. Index 0 = None."""
    if severity not in (1, 2, 3, 4, 5):
        raise ValueError(f"severity must be 1..5, got {severity!r}")
    t = 1.0 if severity == 5 else severity / 5.0
    return [None] + [_at(fn, t) for fn in _CORRUPTION_FNS]


def apply_corruption(pil_img: Image.Image, augmenter) -> Image.Image:
    """Apply a corruption augmenter (or None) to a PIL image."""
    return pil_img if augmenter is None else augmenter(pil_img)


# - mCE-Geo metric (fixed SUES-200 IBN reference) -
EPS_DEN = 5.0


def _checked_r1(values, name):
    if not isinstance(values, dict):
        raise ValueError(f"{name} must be a condition-to-R@1 mapping")
    conditions = CORRUPTION_CONDITIONS[1:]
    missing = set(conditions) - values.keys()
    if missing:
        raise ValueError(f"{name} missing conditions: {sorted(missing)}")
    checked = {}
    for condition in conditions:
        value = values[condition]
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not 0 <= value <= 100:
            raise ValueError(f"{name} {condition} must be a finite R@1 percentage in [0, 100]")
        checked[condition] = float(value)
    return checked


def load_mce_reference(path):
    """Load per-direction SUES-200 IBN R@1 values from a result JSON."""
    with open(path, encoding="utf-8") as f:
        result = json.load(f)
    if not isinstance(result, dict):
        raise ValueError("reference JSON must be an object")
    experiment = result.get("experiment", "")
    if not isinstance(experiment, str) or "ibn" not in experiment.lower() or "sues" not in experiment.lower():
        raise ValueError("reference JSON must identify the SUES-200 IBN experiment")
    per_condition = result.get("final_results")
    if not isinstance(per_condition, dict):
        raise ValueError("reference JSON requires a final_results object")
    reference = {}
    for direction in ("D2S", "S2D"):
        values = {}
        for condition in CORRUPTION_CONDITIONS[1:]:
            try:
                values[condition] = per_condition[condition][direction]["R@1"]
            except (KeyError, TypeError) as exc:
                raise ValueError(f"reference JSON missing {direction} R@1 for {condition}") from exc
        reference[direction] = _checked_r1(values, f"reference {direction}")
    return reference


def mce_geo(per_cond_r1: dict, reference_r1: dict) -> float:
    """Mean per-corruption error ratio against SUES-200 IBN, floor 5 pp."""
    observed = _checked_r1(per_cond_r1, "observed")
    reference = _checked_r1(reference_r1, "reference")
    return sum((100.0 - observed[c]) / max(100.0 - reference[c], EPS_DEN)
               for c in observed) / len(observed)


def group_means(per_cond_r1: dict) -> dict:
    """Mean R@1 within each of {sensor, optical, geometric}."""
    return {g: sum(per_cond_r1[c] for c in conds) / len(conds)
            for g, conds in GROUPS.items()}

