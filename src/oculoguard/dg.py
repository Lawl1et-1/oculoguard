"""Multi-domain training for leave-one-domain-out (LODO) domain generalisation (issue #15).

Protocol (shared by every method, DomainBed-style):
  - each optimisation step draws an equal-size minibatch from every TRAINING domain
    (e.g. 16 + 16 for two domains, effective batch 32), sampled with replacement;
  - 1,200 steps (= 15 x 80, the same number of optimiser steps as the phase-1 baseline);
  - model selection: best mean of per-domain validation QWK over the TRAINING domains only
    (checked every 80 steps). The held-out domain is never touched during training;
  - training-partition images that near-duplicate a locked-test image are excluded
    (data/processed/exclude_train.csv, from scripts/dedup_check.py).

Methods
  erm       : mean cross-entropy over the concatenated multi-domain batch.
  groupdro  : Sagawa et al. 2020. Online weights q_d <- q_d * exp(eta * loss_d), renormalised;
              loss = sum_d q_d * loss_d (eta = 0.01, DomainBed default).
  mixstyle  : Zhou et al. 2021. During training, after ResNet stages 1-3, with p = 0.5, channel
              statistics (mean, std) are mixed with those of a sample from ANOTHER domain
              (lambda ~ Beta(0.1, 0.1)). Inactive at test time.
  dann      : Ganin et al. 2016. Domain classifier (2048-256-D MLP) on pooled features through a
              gradient-reversal layer; coefficient lambda_max * (2 / (1 + exp(-10 p)) - 1), p = progress,
              lambda_max = 0.1 (conservative, to avoid destabilising the 5-grade head).
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import data, gpu_ops, metrics
from .models import build_model
from .utils import RUNS_DIR, device, save_json, set_seed


# ----------------------------------------------------------------------------- data
def load_domain(name: str, split: str, cfg: dict) -> data.Split:
    sp = data.load_split(name, split, cfg["cache_variant"], cfg["cache_size"], limit=cfg.get("limit"),
                         in_memory=cfg.get("in_memory", True))
    ex = data.PROC_DIR / "exclude_train.csv"
    if split in ("train", "val") and ex.exists():
        bad = set(pd.read_csv(ex).query("dataset == @name")["id"].astype(str))
        keep = ~sp.meta["id"].astype(str).isin(bad).values
        if (~keep).any():
            sp = data.Split(sp.name, sp.images[keep], sp.labels[keep], sp.meta[keep].reset_index(drop=True))
    return sp


def domain_batches(splits, per_domain: int, dev, g: torch.Generator):
    """Infinite iterator of (x_uint8, y, d) with `per_domain` samples from each domain."""
    while True:
        xs, ys, ds = [], [], []
        for d, sp in enumerate(splits):
            idx = torch.randint(len(sp), (per_domain,), generator=g).numpy()
            idx.sort()
            xs.append(torch.from_numpy(np.ascontiguousarray(sp.images[idx])))
            ys.append(torch.from_numpy(sp.labels[idx]))
            ds.append(torch.full((per_domain,), d, dtype=torch.long))
        yield (torch.cat(xs).to(dev, non_blocking=True), torch.cat(ys).to(dev), torch.cat(ds).to(dev))


# ----------------------------------------------------------------------------- methods
class MixStyle(nn.Module):
    """Mix per-channel feature statistics with a sample from another domain (training only)."""

    def __init__(self, p: float = 0.5, alpha: float = 0.1, eps: float = 1e-6):
        super().__init__()
        self.p, self.alpha, self.eps = p, alpha, eps
        self.domains: torch.Tensor | None = None  # set before each forward
        self.g: torch.Generator | None = None

    def forward(self, x):
        if not self.training or self.domains is None:
            return x
        if torch.rand(1, generator=self.g, device=x.device).item() > self.p:
            return x
        n = x.shape[0]
        mu = x.mean((2, 3), keepdim=True)
        sig = (x.var((2, 3), keepdim=True) + self.eps).sqrt()
        xn = (x - mu.detach()) / sig.detach()
        lam = torch.distributions.Beta(self.alpha, self.alpha).sample((n, 1, 1, 1)).to(x.device)
        # partner = random sample from a different domain
        perm = torch.empty(n, dtype=torch.long, device=x.device)
        for d in self.domains.unique():
            own = (self.domains == d).nonzero().flatten()
            other = (self.domains != d).nonzero().flatten()
            pick = torch.randint(len(other), (len(own),), generator=self.g, device=x.device)
            perm[own] = other[pick]
        mu2, sig2 = mu[perm], sig[perm]
        return xn * (lam * sig + (1 - lam) * sig2) + (lam * mu + (1 - lam) * mu2)


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, coef):
        ctx.coef = coef
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.coef * g, None


def attach_mixstyle(model, ms: MixStyle):
    """Run MixStyle on the outputs of ResNet stages 1-3 (timm resnet: layer1..layer3)."""
    hooks = []
    for name in ("layer1", "layer2", "layer3"):
        hooks.append(getattr(model, name).register_forward_hook(lambda m, i, o: ms(o)))
    return hooks


# ----------------------------------------------------------------------------- train
def run_dir(cfg: dict) -> Path:
    return RUNS_DIR / cfg["name"] / f"seed{cfg['seed']}"


@torch.no_grad()
def eval_qwk(model, split, cfg, dev) -> float:
    model.eval()
    out = []
    for xb, _, _ in data.iterate(split, cfg["eval_batch_size"], dev):
        x = gpu_ops.prepare_batch(xb, aug="none", norm=cfg["norm"], out_size=cfg["input_size"], g=None)
        out.append(model(x).float().cpu())
    p = metrics.softmax(torch.cat(out).numpy())
    return metrics.qwk(split.labels, p.argmax(1))


def train_dg(cfg: dict) -> Path:
    set_seed(cfg["seed"], deterministic=cfg.get("deterministic", True))
    dev = device()
    out = run_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    save_json(cfg, out / "config.json")
    doms = cfg["train_domains"]
    trains = [load_domain(d, "train", cfg) for d in doms]
    vals = [load_domain(d, "val", cfg) for d in doms]
    print(f"[dg] {cfg['name']} seed={cfg['seed']} method={cfg['method']} train domains "
          + ", ".join(f"{d}:{len(t)}/{len(v)}" for d, t, v in zip(doms, trains, vals)), flush=True)

    model = build_model(cfg["arch"], drop_rate=cfg["drop_rate"], pretrained=cfg["pretrained"]).to(dev)
    params = list(model.parameters())
    method = cfg["method"]
    ms, disc = None, None
    g_dev = torch.Generator(device=dev).manual_seed(cfg["seed"] + 1)
    if method == "mixstyle":
        ms = MixStyle(cfg.get("mixstyle_p", 0.5), cfg.get("mixstyle_alpha", 0.1))
        ms.g = g_dev
        attach_mixstyle(model, ms)
    if method == "dann":
        disc = nn.Sequential(nn.Linear(model.num_features, 256), nn.ReLU(inplace=True), nn.Dropout(0.3),
                             nn.Linear(256, len(doms))).to(dev)
        params += list(disc.parameters())
    q = torch.ones(len(doms), device=dev) / len(doms)  # GroupDRO weights

    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    total, warm, every = cfg["steps"], cfg["warmup_steps"], cfg["eval_every"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    g_cpu = torch.Generator().manual_seed(cfg["seed"])
    per_dom = cfg["batch_size"] // len(doms)
    stream = domain_batches(trains, per_dom, dev, g_cpu)

    best, history, t0, losses = -np.inf, [], time.time(), []
    torch.cuda.reset_peak_memory_stats() if dev.type == "cuda" else None
    for step in range(total):
        model.train()
        if disc is not None:
            disc.train()
        xb, yb, db = next(stream)
        micro = cfg.get("micro_batch") or len(yb)
        if micro < len(yb):  # gradient accumulation (ERM only: the other methods need the whole batch at once)
            if method != "erm":
                raise ValueError("micro_batch < batch_size is only supported for method=erm")
            opt.zero_grad(set_to_none=True)
            tot = 0.0
            for c in range(0, len(yb), micro):
                xc = gpu_ops.prepare_batch(xb[c:c + micro], aug=cfg["aug"], norm=cfg["norm"], out_size=cfg["input_size"], g=g_dev)
                lc = F.cross_entropy(model(xc), yb[c:c + micro]) * (len(yb[c:c + micro]) / len(yb))
                lc.backward()
                tot += lc.item()
            opt.step()
            sched.step()
            losses.append(tot)
            if (step + 1) % every == 0 or step + 1 == total:
                qwks = [eval_qwk(model, v, cfg, dev) for v in vals]
                sel = float(np.mean(qwks))
                rec = {"step": step + 1, "train_loss": float(np.mean(losses)), "val_qwk": dict(zip(doms, qwks)),
                       "selection": sel, "sec": time.time() - t0}
                history.append(rec)
                flag = ""
                if sel > best:
                    best = sel
                    torch.save(model.state_dict(), out / "best.pt")
                    flag = " *"
                print(f"[dg] step {step + 1:4d} loss {rec['train_loss']:.4f} val qwk "
                      + " ".join(f"{d}={v:.3f}" for d, v in zip(doms, qwks)) + f" mean={sel:.4f} ({rec['sec']:.0f}s){flag}", flush=True)
                save_json(history, out / "history.json")
                losses, t0 = [], time.time()
            continue
        x = gpu_ops.prepare_batch(xb, aug=cfg["aug"], norm=cfg["norm"], out_size=cfg["input_size"], g=g_dev)
        if ms is not None:
            ms.domains = db
        feats = model.forward_head(model.forward_features(x), pre_logits=True)
        logits = model.get_classifier()(feats)
        ce = F.cross_entropy(logits, yb, reduction="none")
        if method == "groupdro":
            dl = torch.stack([ce[db == d].mean() for d in range(len(doms))])
            q = q * torch.exp(cfg.get("groupdro_eta", 0.01) * dl.detach())
            q = q / q.sum()
            loss = (q * dl).sum()
        else:
            loss = ce.mean()
        if disc is not None:
            prog = step / total
            coef = cfg.get("dann_lambda", 0.1) * (2 / (1 + math.exp(-10 * prog)) - 1)
            dom_logits = disc(GradReverse.apply(feats, coef))
            loss = loss + F.cross_entropy(dom_logits, db)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        losses.append(loss.item())
        if (step + 1) % every == 0 or step + 1 == total:
            if ms is not None:
                ms.domains = None
            qwks = [eval_qwk(model, v, cfg, dev) for v in vals]
            sel = float(np.mean(qwks))
            rec = {"step": step + 1, "train_loss": float(np.mean(losses)), "val_qwk": dict(zip(doms, qwks)),
                   "selection": sel, "sec": time.time() - t0}
            if method == "groupdro":
                rec["q"] = q.tolist()
            history.append(rec)
            flag = ""
            if sel > best:
                best = sel
                torch.save(model.state_dict(), out / "best.pt")
                flag = " *"
            print(f"[dg] step {step + 1:4d} loss {rec['train_loss']:.4f} val qwk "
                  + " ".join(f"{d}={v:.3f}" for d, v in zip(doms, qwks)) + f" mean={sel:.4f} ({rec['sec']:.0f}s){flag}", flush=True)
            save_json(history, out / "history.json")
            losses, t0 = [], time.time()
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else 0.0
    save_json({"best_val_selection": best, "peak_gpu_mem_gb": peak}, out / "train_summary.json")
    return out
