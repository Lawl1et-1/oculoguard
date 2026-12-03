"""Grad-CAM (Selvaraju et al. 2017) for timm models + simple shortcut diagnostics.

The CAM is taken on the last feature map (`forward_features` output). To check whether
the model looks at the retina or at acquisition artifacts, each CAM is normalised to a
distribution over pixels and we measure the fraction of its mass in:
  - `outside`: outside the fundus disc (corners: should be ~0 for a sane model),
  - `rim`: the outer ring of the disc (radius 0.85-1.0), where field-of-view edges,
    illumination fall-off and camera markers live,
  - `centre`: radius < 0.85 (optic disc, macula, vessels, lesions).
A uniform map would put ~21.5% of its mass outside, ~21.8% on the rim and ~56.7% in the centre.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def gradcam(model, x: torch.Tensor, target: torch.Tensor | None = None):
    """Return (cam (N,H,W) in [0,1], logits). target: class index per sample (default argmax)."""
    model.eval()
    with torch.enable_grad():
        x = x.clone().requires_grad_(False)
        fmap = model.forward_features(x)
        fmap.retain_grad()
        logits = model.forward_head(fmap)
        if target is None:
            target = logits.argmax(1)
        score = logits.gather(1, target.view(-1, 1)).sum()
        model.zero_grad(set_to_none=True)
        score.backward()
    w = fmap.grad.mean((2, 3), keepdim=True)
    cam = F.relu((w * fmap).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    mx = cam.flatten(1).amax(1).view(-1, 1, 1)
    return (cam / (mx + 1e-8)).detach(), logits.detach()


def region_masks(size: int):
    ax = (np.arange(size) - (size - 1) / 2) / (size / 2)
    yy, xx = np.meshgrid(ax, ax, indexing="ij")
    r = np.sqrt(xx ** 2 + yy ** 2)
    return {"centre": r < 0.85, "rim": (r >= 0.85) & (r <= 1.0), "outside": r > 1.0}


def cam_mass(cam: np.ndarray) -> dict:
    """Fraction of CAM mass per region for one (H,W) map."""
    masks = region_masks(cam.shape[-1])
    tot = cam.sum() + 1e-8
    return {k: float(cam[m].sum() / tot) for k, m in masks.items()}


def overlay(img_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    import cv2
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    if heat.shape[:2] != img_rgb.shape[:2]:
        heat = cv2.resize(heat, img_rgb.shape[1::-1])
    return (img_rgb * (1 - alpha) + heat * alpha).astype(np.uint8)
