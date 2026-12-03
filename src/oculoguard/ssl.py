"""SimCLR self-supervised pretraining (Chen et al. 2020) on unlabelled fundus images.

Default pool = APTOS train split + the 1,928 unlabelled APTOS competition test images,
i.e. source-domain data only, so the downstream comparison stays a pure
domain-generalisation setting (no target images seen). The backbone starts from the
ImageNet weights ("continued" in-domain pretraining), which is what is affordable
on a 6 GB GPU.

Views: camera-shift photometric augmentation + rotation/flip + random zoom (1-2x,
the fundus analogue of RandomResizedCrop), then the same input normalisation as the
supervised model.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import data, gpu_ops
from .models import build_model
from .utils import RUNS_DIR, device, save_json, set_seed


class SimCLR(nn.Module):
    def __init__(self, backbone: nn.Module, proj_dim: int = 128):
        super().__init__()
        self.backbone = backbone
        d = backbone.num_features
        self.proj = nn.Sequential(nn.Linear(d, 512), nn.BatchNorm1d(512), nn.ReLU(inplace=True), nn.Linear(512, proj_dim))

    def forward(self, x):
        return self.proj(self.backbone(x))


def nt_xent(z1, z2, tau: float):
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    n = z1.shape[0]
    sim = z @ z.t() / tau
    sim.fill_diagonal_(-1e4)
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, target)


def view(xb, cfg, g):
    x = gpu_ops.to_float(xb)
    x = gpu_ops.photometric(x, "camera", g)
    x = gpu_ops.geometric(x, cfg["ssl_size"], True, g, scale_range=(1.0, 2.0), shift=0.25)
    return gpu_ops.normalize(x, cfg["norm"]).contiguous(memory_format=torch.channels_last)


def pretrain(cfg: dict):
    set_seed(cfg["seed"], deterministic=False)
    dev = device()
    out = RUNS_DIR / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    save_json(cfg, out / "config.json")

    pools = []
    for spec in cfg["ssl_pool"]:
        ds, sp = spec.split("/")
        pools.append(data.load_split(ds, sp, cfg["cache_variant"], cfg["cache_size"], limit=cfg.get("limit")))
    images = np.concatenate([p.images for p in pools])
    pool = data.Split("ssl_pool", images, np.zeros(len(images), dtype=np.int64), None)
    print(f"[ssl] pool {len(pool)} images from {cfg['ssl_pool']}")

    backbone = build_model(cfg["arch"], num_classes=0, drop_rate=0.0, pretrained=cfg["pretrained"])
    model = SimCLR(backbone).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["ssl_lr"], weight_decay=cfg["ssl_weight_decay"])
    steps = (len(pool) // cfg["ssl_batch_size"]) * cfg["ssl_epochs"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    scaler = torch.amp.GradScaler(enabled=cfg["amp"])
    g_cpu = torch.Generator().manual_seed(cfg["seed"])
    g_dev = torch.Generator(device=dev).manual_seed(cfg["seed"] + 1)

    hist = []
    for ep in range(cfg["ssl_epochs"]):
        model.train()
        t0, losses = time.time(), []
        for xb, _, _ in data.iterate(pool, cfg["ssl_batch_size"], dev, shuffle=True, g=g_cpu, drop_last=True):
            v1, v2 = view(xb, cfg, g_dev), view(xb, cfg, g_dev)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=cfg["amp"]):
                z1, z2 = model(v1), model(v2)
            loss = nt_xent(z1.float(), z2.float(), cfg["ssl_tau"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        hist.append({"epoch": ep + 1, "loss": float(np.mean(losses)), "sec": time.time() - t0})
        print(f"[ssl] ep {ep + 1:03d} loss {hist[-1]['loss']:.4f} ({hist[-1]['sec']:.0f}s)", flush=True)
        save_json(hist, out / "history.json")
        if (ep + 1) % 10 == 0 or ep + 1 == cfg["ssl_epochs"]:
            torch.save(model.backbone.state_dict(), out / "backbone.pt")
    return out / "backbone.pt"
