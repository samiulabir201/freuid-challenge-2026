"""Non-AGPL capture-pipeline augmentation (OpenCV + torchvision + Pillow). [SOTA_V3]

Replaces Albumentations so the freeze Docker/dependency graph stays Apache-compatible.
API stays ``transform(image=np.ndarray) -> {"image": FloatTensor}`` for Dataset
compatibility.

CaptureAug M1 (train, ``capture=True``): JPEG recompress, downscale-upscale,
perspective/affine, brightness/contrast/WB-ish color jitter, glare/shadow proxies,
blur/noise. M2 adds moiré, halftone dot-screen, chromatic aberration for the
recapture OOD axis (private test emphasizes print-and-recapture).

SOTA paired mode (:func:`build_paired_train_transform`): every image yields TWO
views of the *same* geometric base — (a) a mild born-digital finish and (b) a full
simulated print/screen **recapture chain** — stacked to a ``(2,3,H,W)`` tensor.
The training loop adds a score-consistency penalty between the views, forcing
the fraud score to be invariant to the capture pipeline (the exact
digital→recaptured shift the private test probes).
"""

from __future__ import annotations

import io
import random
from typing import Sequence

import cv2
import numpy as np
import torch

# NOTE: PIL and torchvision are imported lazily inside `_color_jitter` (train-only).
# The eval/inference path uses cv2 + numpy + torch only, so inference never imports
# torchvision/PIL — avoids Colab pillow/torchvision version breakage at submit time.

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _letterbox(img: np.ndarray, size: int) -> np.ndarray:
    """Resize longest side to ``size`` and pad to square with black borders."""
    h, w = img.shape[:2]
    scale = size / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    top = (size - nh) // 2
    left = (size - nw) // 2
    canvas[top : top + nh, left : left + nw] = resized
    return canvas


def _jpeg_recompress(img: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                           [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return img
    dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if dec is None:
        return img
    return cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)


def _down_up(img: np.ndarray, scale: float) -> np.ndarray:
    h, w = img.shape[:2]
    nh, nw = max(8, int(h * scale)), max(8, int(w * scale))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _perspective(img: np.ndarray, scale: float) -> np.ndarray:
    h, w = img.shape[:2]
    jitter = np.float32([
        [random.uniform(-scale, scale) * w, random.uniform(-scale, scale) * h],
        [random.uniform(-scale, scale) * w, random.uniform(-scale, scale) * h],
        [random.uniform(-scale, scale) * w, random.uniform(-scale, scale) * h],
        [random.uniform(-scale, scale) * w, random.uniform(-scale, scale) * h],
    ])
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    dst = src + jitter
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)


def _affine(img: np.ndarray, degrees: float, shear: float, scale: float) -> np.ndarray:
    h, w = img.shape[:2]
    center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, degrees, scale)
    M[0, 2] += random.uniform(-shear, shear) * w * 0.02
    M[1, 2] += random.uniform(-shear, shear) * h * 0.02
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)


def _glare(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    out = img.astype(np.float32)
    cx, cy = random.randint(0, w - 1), random.randint(0, h - 1)
    radius = random.randint(max(8, min(h, w) // 12), max(16, min(h, w) // 4))
    Y, X = np.ogrid[:h, :w]
    mask = ((X - cx) ** 2 + (Y - cy) ** 2).astype(np.float32)
    blob = np.exp(-mask / (2.0 * (radius ** 2)))
    strength = random.uniform(40.0, 110.0)
    out += blob[..., None] * strength
    return np.clip(out, 0, 255).astype(np.uint8)


def _shadow(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    out = img.astype(np.float32)
    x1, x2 = sorted(random.sample(range(w), 2))
    overlay = np.linspace(1.0, random.uniform(0.45, 0.75), x2 - x1 + 1)
    out[:, x1 : x2 + 1] *= overlay[None, :, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def _color_jitter(img: np.ndarray, b: float, c: float, s: float) -> np.ndarray:
    from PIL import Image  # lazy: train-only, keeps inference free of PIL/torchvision
    from torchvision.transforms import functional as TF

    pil = Image.fromarray(img)
    if b:
        pil = TF.adjust_brightness(pil, 1.0 + random.uniform(-b, b))
    if c:
        pil = TF.adjust_contrast(pil, 1.0 + random.uniform(-c, c))
    if s:
        pil = TF.adjust_saturation(pil, 1.0 + random.uniform(-s, s))
    hue = random.uniform(-0.04, 0.04)
    pil = TF.adjust_hue(pil, hue)
    return np.asarray(pil)


def _wb_shift(img: np.ndarray) -> np.ndarray:
    """Per-channel gain — recapture white-balance / illuminant shift."""
    gains = np.array(
        [random.uniform(0.85, 1.15) for _ in range(3)], dtype=np.float32
    )
    out = img.astype(np.float32) * gains[None, None, :]
    return np.clip(out, 0, 255).astype(np.uint8)


def _blur_noise(img: np.ndarray) -> np.ndarray:
    choice = random.choice(["gauss", "motion", "noise"])
    if choice == "gauss":
        k = random.choice([3, 5])
        return cv2.GaussianBlur(img, (k, k), 0)
    if choice == "motion":
        k = random.choice([3, 5])
        kernel = np.zeros((k, k), dtype=np.float32)
        kernel[k // 2, :] = 1.0 / k
        return cv2.filter2D(img, -1, kernel)
    noise = np.random.normal(0, random.uniform(4.0, 12.0), img.shape).astype(np.float32)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _moire(img: np.ndarray) -> np.ndarray:
    """Screen-recapture moiré proxy (2025 DPAD literature: spectral interference cues)."""
    h, w = img.shape[:2]
    y = np.arange(h, dtype=np.float32)[:, None]
    x = np.arange(w, dtype=np.float32)[None, :]
    f1, f2 = random.uniform(0.07, 0.16), random.uniform(0.05, 0.13)
    a1, a2 = random.uniform(0, np.pi), random.uniform(0, np.pi)
    pattern = np.sin(f1 * (x * np.cos(a1) + y * np.sin(a1)))
    pattern += np.sin(f2 * (x * np.cos(a2) + y * np.sin(a2)))
    pattern /= np.abs(pattern).max() + 1e-6
    strength = random.uniform(8.0, 26.0)
    out = img.astype(np.float32) + pattern[..., None] * strength
    return np.clip(out, 0, 255).astype(np.uint8)


def _halftone_proxy(img: np.ndarray) -> np.ndarray:
    """Print halftone / coarse dot-grid proxy via aggressive down-up."""
    h, w = img.shape[:2]
    factor = random.uniform(0.12, 0.32)
    nh, nw = max(4, int(h * factor)), max(4, int(w * factor))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def _dot_screen(img: np.ndarray) -> np.ndarray:
    """Print halftone dot-screen: threshold luminance against a rotated sinusoidal
    dot grid, blend back, then ink-spread blur (CCS'25 halftone-physics proxy)."""
    h, w = img.shape[:2]
    cell = random.uniform(2.5, 6.0)
    ang = random.uniform(0, np.pi)
    y = np.arange(h, dtype=np.float32)[:, None]
    x = np.arange(w, dtype=np.float32)[None, :]
    u = (x * np.cos(ang) + y * np.sin(ang)) * (2.0 * np.pi / cell)
    v = (-x * np.sin(ang) + y * np.cos(ang)) * (2.0 * np.pi / cell)
    screen = (np.cos(u) + np.cos(v)) * 0.25 + 0.5  # dot grid in [0,1]
    gray = img.astype(np.float32) / 255.0
    dotted = (gray > screen[..., None]).astype(np.float32)
    alpha = random.uniform(0.15, 0.45)
    out = (1.0 - alpha) * gray + alpha * dotted
    out = cv2.GaussianBlur(out, (3, 3), 0)
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def _chromatic_aberration(img: np.ndarray) -> np.ndarray:
    """Lens/channel misalignment proxy common in phone recapture."""
    h, w = img.shape[:2]
    px = random.uniform(0.5, 2.5)
    out = img.copy()
    M_r = np.float32([[1, 0, px], [0, 1, 0]])
    M_b = np.float32([[1, 0, -px], [0, 1, 0]])
    out[..., 0] = cv2.warpAffine(
        img[..., 0], M_r, (w, h), borderMode=cv2.BORDER_REFLECT_101
    )
    out[..., 2] = cv2.warpAffine(
        img[..., 2], M_b, (w, h), borderMode=cv2.BORDER_REFLECT_101
    )
    return out


def _recapture_chain(img: np.ndarray, s: float) -> np.ndarray:
    """Full simulated print/screen-and-recapture pipeline, in physical order:
    print artifacts → optics/geometry → sensor → compression. Label-preserving:
    applied equally to both classes so it teaches capture *invariance*, never a
    fraud cue."""
    # print / display artifacts
    if random.random() < 0.5:
        img = _dot_screen(img)
    elif random.random() < 0.5:
        img = _halftone_proxy(img)
    if random.random() < 0.6:
        img = _moire(img)
    # optics / viewpoint
    if random.random() < 0.7:
        img = _perspective(img, scale=random.uniform(0.02, 0.06))
    if random.random() < 0.35:
        img = _chromatic_aberration(img)
    # illumination / sensor
    if random.random() < 0.7:
        img = _wb_shift(img)
    if random.random() < 0.3:
        img = _glare(img)
    if random.random() < 0.3:
        img = _shadow(img)
    if random.random() < 0.6 * s + 0.2:
        img = _blur_noise(img)
    if random.random() < 0.45:
        img = _down_up(img, scale=random.uniform(0.5, 0.9))
    # recompression always happens on a recapture
    img = _jpeg_recompress(img, quality=random.randint(30, 80))
    return img


def _to_tensor(img: np.ndarray, mean: Sequence[float], std: Sequence[float]) -> torch.Tensor:
    # copy: OpenCV views are often non-writable; in-place div_ would warn/UB
    t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div_(255.0)
    mean_t = torch.tensor(mean, dtype=t.dtype).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=t.dtype).view(3, 1, 1)
    return t.sub_(mean_t).div_(std_t)


class _Compose:
    def __init__(self, fn):
        self.fn = fn

    def __call__(self, image: np.ndarray):
        return {"image": self.fn(image)}


def _geom_crop(img: np.ndarray, image_size: int, s: float, capture: bool) -> np.ndarray:
    """Shared geometry: mild affine/perspective, letterbox 1.12×, random crop."""
    if capture and random.random() < 0.55 * s + 0.2:
        img = _affine(
            img,
            degrees=random.uniform(-4, 4),
            shear=random.uniform(0.5, 3.0),
            scale=random.uniform(0.95, 1.05),
        )
    if capture and random.random() < 0.3 * s:
        img = _perspective(img, scale=random.uniform(0.02, 0.05))
    long = int(image_size * 1.12)
    img = _letterbox(img, long)
    top = random.randint(0, max(0, long - image_size))
    left = random.randint(0, max(0, long - image_size))
    return img[top : top + image_size, left : left + image_size]


def build_train_transform(
    image_size: int = 518,
    strength: float = 0.5,
    capture: bool = True,
    mean=IMAGENET_MEAN,
    std=IMAGENET_STD,
):
    """CaptureAug M1+M2 single-view training pipeline (non-AGPL)."""
    s = float(max(0.0, min(1.0, strength)))

    def _apply(img: np.ndarray) -> torch.Tensor:
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"expected HxWx3 RGB, got {getattr(img, 'shape', None)}")
        img = _geom_crop(img, image_size, s, capture)

        if capture:
            if random.random() < 0.7:
                img = _jpeg_recompress(img, quality=random.randint(35, 90))
            if random.random() < 0.35 * s:
                img = _down_up(img, scale=random.uniform(0.5, 0.9))
            if random.random() < 0.55:
                img = _color_jitter(img, b=0.2, c=0.2, s=0.2)
            if random.random() < 0.2 * s:
                img = _glare(img)
            if random.random() < 0.25 * s:
                img = _shadow(img)
            if random.random() < 0.4 * s:
                img = _blur_noise(img)
            # M2: recapture-specific (private test is recapture-heavy)
            if random.random() < 0.35 * s + 0.1:
                img = _moire(img)
            if random.random() < 0.25 * s:
                img = _halftone_proxy(img)
            if random.random() < 0.2 * s:
                img = _chromatic_aberration(img)

        return _to_tensor(img, mean, std)

    return _Compose(_apply)


def build_paired_train_transform(
    image_size: int = 512,
    strength: float = 0.6,
    mean=IMAGENET_MEAN,
    std=IMAGENET_STD,
):
    """SOTA dual-view pipeline → ``(2,3,H,W)`` tensor per sample.

    View A = born-digital finish (mild jpeg/color/blur) of the geometric base.
    View B = :func:`_recapture_chain` of the SAME base. The train loop penalizes
    score disagreement between the views (capture-consistency)."""
    s = float(max(0.0, min(1.0, strength)))

    def _apply(img: np.ndarray) -> torch.Tensor:
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"expected HxWx3 RGB, got {getattr(img, 'shape', None)}")
        base = _geom_crop(img, image_size, s, capture=True)

        a = base
        if random.random() < 0.7:
            a = _jpeg_recompress(a, quality=random.randint(45, 95))
        if random.random() < 0.5:
            a = _color_jitter(a, b=0.15, c=0.15, s=0.15)
        if random.random() < 0.25 * s:
            a = _blur_noise(a)

        b = _recapture_chain(base, s)

        return torch.stack([_to_tensor(a, mean, std), _to_tensor(b, mean, std)])

    return _Compose(_apply)


def build_eval_transform(
    image_size: int = 518,
    mean=IMAGENET_MEAN,
    std=IMAGENET_STD,
):
    """Deterministic letterbox + normalize (inference / val)."""

    def _apply(img: np.ndarray) -> torch.Tensor:
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"expected HxWx3 RGB, got {getattr(img, 'shape', None)}")
        return _to_tensor(_letterbox(img, image_size), mean, std)

    return _Compose(_apply)
