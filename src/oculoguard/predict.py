"""Inference on source and external sets, with optional test-time adaptation.

tta modes
---------
none      : frozen model, BatchNorm uses source running statistics.
bn_adapt  : BatchNorm statistics re-estimated on the (unlabelled) target set
            (Schneider et al. 2020); weights unchanged. Transductive: uses all target images.
tent      : online entropy minimisation of BatchNorm affine parameters with batch
            statistics (Wang et al. 2021, ICLR). One pass, predictions emitted online.

Outputs one .npz per evaluation set:
    runs/<name>/seed<k>/preds/<tta>/<dataset>_<split>.npz
    keys: logits (N,C) float32, mc_logits (T,N,C) float16 [tta=none|bn_adapt], labels, ids
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from . import data, gpu_ops
from .models import build_model, predict_logits
from .utils import device, set_seed


def load_model(run: Path, cfg: dict, dev) -> nn.Module:
    model = build_model(cfg["arch"], drop_rate=cfg["drop_rate"], pretrained=False)
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
    return model.to(dev).eval()


def _bn_layers(model):
    return [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]


def _input(xb, cfg):
    x = gpu_ops.prepare_batch(xb, aug="none", norm=cfg["norm"], out_size=cfg["input_size"], g=None)
    return x


@torch.no_grad()
def bn_adapt(model: nn.Module, split: data.Split, cfg: dict, dev) -> nn.Module:
    model = copy.deepcopy(model)
    for bn in _bn_layers(model):
        bn.reset_running_stats()
        bn.momentum = None  # cumulative moving average over the whole target set
    model.train()
    for xb, _, _ in data.iterate(split, cfg["eval_batch_size"], dev):
        with torch.autocast(dev.type, dtype=torch.float16, enabled=cfg["amp"]):
            model(_input(xb, cfg))
    return model.eval()


def tent(model: nn.Module, split: data.Split, cfg: dict, dev, lr: float = 1e-4, batch_size: int = 32, seed: int = 0):
    """Return online Tent logits for `split` (shuffled order, mapped back to original order)."""
    model = copy.deepcopy(model)
    model.train()  # BN uses batch statistics; dropout must stay off -> disable it explicitly
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.eval()
    model.drop_rate = 0.0
    params = []
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.track_running_stats = False
            m.running_mean, m.running_var = None, None
            params += [m.weight, m.bias]
    for p in model.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999))
    g = torch.Generator().manual_seed(seed)
    logits = np.zeros((len(split), data.NUM_CLASSES), dtype=np.float32)
    for xb, _, idx in data.iterate(split, batch_size, dev, shuffle=True, g=g):
        if len(idx) < 2:  # batch statistics need >1 sample
            continue
        with torch.autocast(dev.type, dtype=torch.float16, enabled=cfg["amp"]):
            out = model(_input(xb, cfg)).float()
        ent = -(out.softmax(1) * out.log_softmax(1)).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        ent.backward()
        opt.step()
        logits[idx] = out.detach().cpu().numpy()
    return logits


@torch.no_grad()
def plain(model, split, cfg, dev, mc_samples: int):
    logits, mcs = [], []
    for xb, _, _ in data.iterate(split, cfg["eval_batch_size"], dev):
        with torch.autocast(dev.type, dtype=torch.float16, enabled=cfg["amp"]):
            lg, mc = predict_logits(model, _input(xb, cfg), mc_samples, cfg["drop_rate"])
        logits.append(lg.float().cpu())
        if mc is not None:
            mcs.append(mc.float().cpu())
    logits = torch.cat(logits).numpy()
    mc = torch.cat(mcs, 1).numpy().astype(np.float16) if mcs else None
    return logits, mc


def predict_run(run: Path, cfg: dict, eval_sets: list[str], tta: str = "none", mc_samples: int = 20,
                limit: int | None = None) -> None:
    dev = device()
    set_seed(cfg["seed"])
    base = load_model(run, cfg, dev)
    out_dir = run / "preds" / tta
    out_dir.mkdir(parents=True, exist_ok=True)
    for spec in eval_sets:
        ds, sp = spec.split("/")
        if tta != "none" and sp == "val":  # validation is only used without TTA (temperature scaling)
            continue
        try:
            split = data.load_split(ds, sp, cfg["cache_variant"], cfg["cache_size"], limit=limit,
                                    in_memory=cfg.get("in_memory", True))
        except FileNotFoundError:
            print(f"[predict] skip {spec}: cache not found")
            continue
        if tta == "none":
            logits, mc = plain(base, split, cfg, dev, mc_samples)
        elif tta == "bn_adapt":
            logits, mc = plain(bn_adapt(base, split, cfg, dev), split, cfg, dev, mc_samples)
        elif tta == "tent":
            logits, mc = tent(base, split, cfg, dev, seed=cfg["seed"]), None
        else:
            raise ValueError(tta)
        payload = {"logits": logits, "labels": split.labels, "ids": split.meta["id"].astype(str).values}
        if mc is not None:
            payload["mc_logits"] = mc
        np.savez_compressed(out_dir / f"{ds}_{sp}.npz", **payload)
        acc = (logits.argmax(1) == split.labels).mean()
        print(f"[predict] {run.parent.name}/{run.name} tta={tta} {spec}: n={len(split)} acc={acc:.3f}")
