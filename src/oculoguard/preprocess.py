"""Offline fundus preprocessing (CPU, OpenCV).

Pipeline for every image, whatever the dataset:
  1. circular crop: find the fundus disc by thresholding, crop its bounding box,
     pad to a square so the disc is centred;
  2. resize to `size` (default 256);
  3. black out everything outside the disc (removes camera borders/markers that a
     model could use as a shortcut to recognise the dataset);
  4. optional CLAHE on the L channel (LAB).

Ben Graham normalisation (I*4 - Gauss(I)*4 + 128) is *not* baked into the cache:
it is applied on the GPU after augmentation (see `gpu_ops.ben_graham`) so that
simulated camera shifts happen before normalisation, as they would in reality.
`ben_graham_np` below is the reference CPU implementation used by the demo and tests.
"""
from __future__ import annotations

import cv2
import numpy as np


def find_disc(img: np.ndarray, tol: int = 10) -> tuple[int, int, int, int]:
    """Bounding box (y0, y1, x0, x1) of the bright fundus disc in an RGB uint8 image."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mask = gray > tol
    if mask.sum() < 0.01 * mask.size:  # almost black image: keep everything
        return 0, img.shape[0], 0, img.shape[1]
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1


def crop_pad_resize(arr: np.ndarray, bbox, size: int, interp=None) -> np.ndarray:
    """Apply the disc crop `bbox` = (y0, y1, x0, x1), centre-pad to square and resize.

    Works for images (H,W,3) and masks (H,W); used to map IDRiD lesion masks exactly
    like their images.
    """
    y0, y1, x0, x1 = bbox
    arr = arr[y0:y1, x0:x1]
    h, w = arr.shape[:2]
    side = max(h, w)
    canvas = np.zeros((side, side) + arr.shape[2:], dtype=arr.dtype)
    oy, ox = (side - h) // 2, (side - w) // 2
    canvas[oy:oy + h, ox:ox + w] = arr
    if interp is None:
        interp = cv2.INTER_AREA if side > size else cv2.INTER_CUBIC
    return cv2.resize(canvas, (size, size), interpolation=interp)


def circular_crop(img: np.ndarray, size: int = 256, tol: int = 10) -> np.ndarray:
    """Crop to the disc, pad to square, resize, and mask outside the circle."""
    out = crop_pad_resize(img, find_disc(img, tol), size)
    return out * disc_mask(size)[..., None]


def disc_mask(size: int, radius_frac: float = 0.5) -> np.ndarray:
    """uint8 {0,1} mask of a centred circle with radius radius_frac * size."""
    yy, xx = np.mgrid[:size, :size]
    c = (size - 1) / 2
    return (((yy - c) ** 2 + (xx - c) ** 2) <= (radius_frac * size) ** 2).astype(np.uint8)


def clahe(img: np.ndarray, clip: float = 2.0, grid: int = 8) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    eq = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))
    lab[..., 0] = eq.apply(lab[..., 0])
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return out * disc_mask(img.shape[0])[..., None]


def ben_graham_np(img: np.ndarray, sigma_frac: float = 1 / 30, thresh: int = 8, erode_frac: float = 0.02) -> np.ndarray:
    """Reference FOV-aware Ben Graham normalisation (mirrors gpu_ops.ben_graham) on RGB uint8."""
    x = img.astype(np.float32) / 255
    m = (x.max(-1) > thresh / 255).astype(np.float32)
    k = max(1, int(round(erode_frac * img.shape[0]))) * 2 + 1
    m = cv2.erode(m, np.ones((k, k), np.uint8))
    sigma = img.shape[0] * sigma_frac
    num = cv2.GaussianBlur(x * m[..., None], (0, 0), sigma)
    den = np.maximum(cv2.GaussianBlur(m, (0, 0), sigma), 1e-3)[..., None]
    out = np.clip(4 * x - 4 * num / den + 0.5, 0, 1)
    out = out * m[..., None] + 0.5 * (1 - m[..., None])
    return (out * 255).round().astype(np.uint8)


def load_rgb(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"cannot read {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def preprocess_file(path: str, size: int = 256, variant: str = "crop") -> np.ndarray:
    img = circular_crop(load_rgb(path), size)
    if variant == "clahe":
        img = clahe(img)
    elif variant != "crop":
        raise ValueError(variant)
    return img
