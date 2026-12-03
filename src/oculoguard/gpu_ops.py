"""Batched GPU augmentation + normalisation.

Images live in RAM as uint8 NHWC (256x256, disc already masked). A batch is moved
to the GPU and goes through:

    photometric "camera" shifts  ->  geometric (flip/rotate/scale, resample to 224)
    ->  input normalisation (Ben Graham or ImageNet)  ->  model

Every random draw uses an explicit torch.Generator, so runs are reproducible.

Augmentation levels
-------------------
none      : resample to the input size only (evaluation).
standard  : flips, any rotation, scale 0.9-1.1, small brightness/contrast jitter.
camera    : standard + simulated acquisition shifts, each applied per sample with
            some probability: white-balance colour cast, brightness, contrast,
            saturation, gamma, defocus blur, low resolution (down/up-sampling),
            sensor noise, uneven illumination (vignetting / gradient).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def to_float(batch_u8: torch.Tensor) -> torch.Tensor:
    """uint8 NHWC -> float NCHW in [0, 1]."""
    return batch_u8.permute(0, 3, 1, 2).float().div_(255.0)


def circle_mask(size: int, device, radius_frac: float = 0.5) -> torch.Tensor:
    ax = torch.arange(size, device=device, dtype=torch.float32)
    c = (size - 1) / 2
    yy, xx = torch.meshgrid(ax, ax, indexing="ij")
    return (((yy - c) ** 2 + (xx - c) ** 2) <= (radius_frac * size) ** 2).float()[None, None]


def _gauss_kernel1d(sigma: float, device) -> torch.Tensor:
    radius = max(1, int(math.ceil(3 * sigma)))
    x = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur with reflect padding, same sigma for the whole batch."""
    if sigma <= 0:
        return x
    k = _gauss_kernel1d(sigma, x.device)
    c = x.shape[1]
    r = (k.numel() - 1) // 2
    kx = k.view(1, 1, 1, -1).repeat(c, 1, 1, 1)
    ky = k.view(1, 1, -1, 1).repeat(c, 1, 1, 1)
    pad_mode = "reflect" if r < min(x.shape[-2:]) else "replicate"
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode=pad_mode), kx, groups=c)
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode=pad_mode), ky, groups=c)
    return x


def fov_mask(x: torch.Tensor, thresh: float = 0.03, erode_frac: float = 0.02) -> torch.Tensor:
    """Per-image field-of-view mask (N,1,H,W) from non-black pixels, slightly eroded.

    Handles truncated discs (flat top/bottom edges, common in IDRiD and APTOS),
    which a fixed circular mask does not.
    """
    m = (x.amax(1, keepdim=True) > thresh).float()
    k = max(1, int(round(erode_frac * x.shape[-1]))) * 2 + 1
    return -F.max_pool2d(-m, k, stride=1, padding=k // 2)  # erosion = min-pool


def ben_graham(x: torch.Tensor, sigma_frac: float = 1 / 30) -> torch.Tensor:
    """FOV-aware Ben Graham normalisation on float [0,1] NCHW.

    out = 4*x - 4*local_mean + 0.5 inside the field of view, 0.5 outside, where
    local_mean = G*(x*m) / G*m (normalised convolution), so the black background does
    not leak into the local mean and create bright/dark halos at the FOV border.
    """
    size = x.shape[-1]
    m = fov_mask(x)
    sigma = size * sigma_frac
    local = gaussian_blur(x * m, sigma) / gaussian_blur(m, sigma).clamp_min(1e-3)
    out = (4 * x - 4 * local + 0.5).clamp_(0, 1)
    return out * m + 0.5 * (1 - m)


def normalize(x: torch.Tensor, mode: str) -> torch.Tensor:
    """Final model-input normalisation. mode: 'ben' or 'imagenet'."""
    if mode == "ben":
        x = ben_graham(x)
        return (x - 0.5) / 0.25
    if mode == "imagenet":
        mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
        return (x - mean) / std
    raise ValueError(mode)


def _u(n, lo, hi, g, device):
    return torch.rand(n, generator=g, device=device) * (hi - lo) + lo


def _bern(n, p, g, device):
    return torch.rand(n, generator=g, device=device) < p


def geometric(x: torch.Tensor, out_size: int, train: bool, g: torch.Generator | None,
              scale_range=(0.9, 1.1), shift: float = 0.05) -> torch.Tensor:
    """Flip / rotate / scale and resample to out_size x out_size (scale > 1 zooms in)."""
    n, dev = x.shape[0], x.device
    if not train:
        return F.interpolate(x, size=(out_size, out_size), mode="bilinear", align_corners=False, antialias=True)
    ang = _u(n, -math.pi, math.pi, g, dev)
    scale = _u(n, *scale_range, g, dev)
    flip = torch.where(_bern(n, 0.5, g, dev), -1.0, 1.0)
    tx, ty = _u(n, -shift, shift, g, dev), _u(n, -shift, shift, g, dev)
    cos, sin = torch.cos(ang) / scale, torch.sin(ang) / scale
    theta = torch.stack([torch.stack([cos * flip, -sin, tx], 1), torch.stack([sin * flip, cos, ty], 1)], 1)
    # antialias: shrink first, then rotate
    x = F.interpolate(x, size=(out_size, out_size), mode="bilinear", align_corners=False, antialias=True)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def photometric(x: torch.Tensor, level: str, g: torch.Generator | None) -> torch.Tensor:
    """Per-sample photometric shifts on float [0,1] NCHW (disc masked)."""
    n, dev, size = x.shape[0], x.device, x.shape[-1]
    mask = (x.amax(1, keepdim=True) > 0).float()
    if level == "standard":
        b = _u(n, 0.9, 1.1, g, dev).view(n, 1, 1, 1)
        c = _u(n, 0.9, 1.1, g, dev).view(n, 1, 1, 1)
        mean = (x * mask).sum((1, 2, 3), keepdim=True) / (3 * mask.sum((1, 2, 3), keepdim=True) + 1e-6)
        return (((x * b) - mean) * c + mean).clamp(0, 1) * mask
    if level != "camera":
        raise ValueError(level)

    # white-balance colour cast (per-channel gain)
    gains = torch.where(_bern(n, 0.8, g, dev)[:, None], _u(3 * n, 0.75, 1.25, g, dev).view(n, 3), torch.ones(n, 3, device=dev))
    x = x * gains.view(n, 3, 1, 1)
    # brightness
    x = x * _u(n, 0.6, 1.4, g, dev).view(n, 1, 1, 1)
    # contrast around the disc mean
    mean = (x * mask).sum((1, 2, 3), keepdim=True) / (3 * mask.sum((1, 2, 3), keepdim=True) + 1e-6)
    x = (x - mean) * _u(n, 0.6, 1.4, g, dev).view(n, 1, 1, 1) + mean
    # saturation
    gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
    s = _u(n, 0.6, 1.4, g, dev).view(n, 1, 1, 1)
    x = (x - gray) * s + gray
    x = x.clamp(0, 1)
    # gamma
    gam = torch.where(_bern(n, 0.5, g, dev), _u(n, 0.7, 1.5, g, dev), torch.ones(n, device=dev))
    x = x.clamp_min(1e-6) ** gam.view(n, 1, 1, 1)
    # uneven illumination: linear gradient in a random direction + radial vignetting
    ill = _bern(n, 0.4, g, dev)
    if ill.any():
        ax = torch.linspace(-1, 1, size, device=dev)
        yy, xx = torch.meshgrid(ax, ax, indexing="ij")
        phi = _u(n, 0, 2 * math.pi, g, dev).view(n, 1, 1)
        amp = _u(n, 0.0, 0.4, g, dev).view(n, 1, 1)
        vig = _u(n, 0.0, 0.5, g, dev).view(n, 1, 1)
        field = 1 + amp * (torch.cos(phi) * xx + torch.sin(phi) * yy) - vig * (xx ** 2 + yy ** 2)
        field = torch.where(ill.view(n, 1, 1), field, torch.ones_like(field))
        x = x * field.clamp(0.2, 2).unsqueeze(1)
    # defocus blur (grouped by sigma level to keep it batched)
    blur_lvl = torch.where(_bern(n, 0.4, g, dev), torch.randint(1, 4, (n,), generator=g, device=dev), torch.zeros(n, dtype=torch.long, device=dev))
    for lvl, sigma in ((1, 0.8), (2, 1.5), (3, 2.5)):
        idx = (blur_lvl == lvl).nonzero().flatten()
        if idx.numel():
            x[idx] = gaussian_blur(x[idx], sigma)
    # low resolution: down-sample then up-sample
    res_lvl = torch.where(_bern(n, 0.4, g, dev), torch.randint(1, 4, (n,), generator=g, device=dev), torch.zeros(n, dtype=torch.long, device=dev))
    for lvl, f in ((1, 0.5), (2, 0.35), (3, 0.25)):
        idx = (res_lvl == lvl).nonzero().flatten()
        if idx.numel():
            small = F.interpolate(x[idx], scale_factor=f, mode="bilinear", align_corners=False, antialias=True)
            x[idx] = F.interpolate(small, size=(size, size), mode="bilinear", align_corners=False)
    # sensor noise
    noise_std = torch.where(_bern(n, 0.3, g, dev), _u(n, 0.0, 0.04, g, dev), torch.zeros(n, device=dev))
    x = x + torch.randn(x.shape, generator=g, device=dev) * noise_std.view(n, 1, 1, 1)
    # truncated field of view: some cameras cut the top/bottom of the disc (e.g. IDRiD)
    cut = torch.where(_bern(n, 0.3, g, dev), _u(n, 0.0, 0.15, g, dev), torch.zeros(n, device=dev))
    rows = torch.arange(size, device=dev, dtype=torch.float32).view(1, size) / size
    band = ((rows >= cut.view(n, 1)) & (rows < 1 - cut.view(n, 1))).float().view(n, 1, size, 1)
    return x.clamp(0, 1) * mask * band


def prepare_batch(batch_u8: torch.Tensor, *, aug: str, norm: str, out_size: int, g: torch.Generator | None) -> torch.Tensor:
    """uint8 NHWC (on device) -> normalised model input NCHW."""
    x = to_float(batch_u8)
    train = aug != "none"
    if aug in ("standard", "camera"):
        x = photometric(x, aug, g)
    x = geometric(x, out_size, train, g)
    return normalize(x, norm)
