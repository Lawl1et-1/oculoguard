"""Supervised training on the source dataset (APTOS) with model selection on source val.

Nothing from the external datasets is touched here.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import data, gpu_ops, metrics
from .models import build_model, load_backbone_weights
from .utils import RUNS_DIR, device, save_json, set_seed


def run_dir(cfg: dict) -> Path:
    return RUNS_DIR / cfg["name"] / f"seed{cfg['seed']}"


@torch.no_grad()
def evaluate_logits(model, split: data.Split, cfg: dict, dev) -> np.ndarray:
    model.eval()
    out = []
    for xb, _, _ in data.iterate(split, cfg["eval_batch_size"], dev):
        x = gpu_ops.prepare_batch(xb, aug="none", norm=cfg["norm"], out_size=cfg["input_size"], g=None)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=cfg["amp"]):
            out.append(model(x).float().cpu())
    return torch.cat(out).numpy()


def train(cfg: dict) -> Path:
    set_seed(cfg["seed"], deterministic=cfg.get("deterministic", True))
    dev = device()
    out = run_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    save_json(cfg, out / "config.json")

    src = cfg["source"]
    mem = cfg.get("in_memory", True)  # False: memory-map large caches instead of loading them into RAM
    train_split = data.load_split(src, "train", cfg["cache_variant"], cfg["cache_size"], limit=cfg.get("limit"), in_memory=mem)
    val_split = data.load_split(src, "val", cfg["cache_variant"], cfg["cache_size"], limit=cfg.get("limit"), in_memory=mem)
    print(f"[train] {cfg['name']} seed={cfg['seed']}  train={len(train_split)} val={len(val_split)}")

    model = build_model(cfg["arch"], drop_rate=cfg["drop_rate"], pretrained=cfg["pretrained"])
    if cfg.get("init_backbone"):
        bb = Path(cfg["init_backbone"])
        load_backbone_weights(model, str(bb if bb.is_absolute() else RUNS_DIR.parent / bb))
        print(f"[train] loaded backbone {cfg['init_backbone']}")
    model = model.to(dev)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps_per_epoch = len(train_split) // cfg["batch_size"]
    total = steps_per_epoch * cfg["epochs"]
    warm = steps_per_epoch * cfg["warmup_epochs"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler(enabled=cfg["amp"])

    g_cpu = torch.Generator().manual_seed(cfg["seed"])
    g_dev = torch.Generator(device=dev).manual_seed(cfg["seed"] + 1)

    # optional class weighting (off by default)
    weight = None
    if cfg.get("class_weighted"):
        counts = np.bincount(train_split.labels, minlength=data.NUM_CLASSES).astype(float)
        weight = torch.tensor(counts.sum() / (data.NUM_CLASSES * np.maximum(counts, 1)), dtype=torch.float32, device=dev)

    best_qwk, history = -np.inf, []
    t_start = time.time()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for ep in range(cfg["epochs"]):
        model.train()
        t0, losses = time.time(), []
        micro = cfg.get("micro_batch") or cfg["batch_size"]  # gradient accumulation when < batch_size
        for xb, yb, _ in data.iterate(train_split, cfg["batch_size"], dev, shuffle=True, g=g_cpu, drop_last=True):
            opt.zero_grad(set_to_none=True)
            batch_loss = 0.0
            for c in range(0, len(yb), micro):
                x = gpu_ops.prepare_batch(xb[c:c + micro], aug=cfg["aug"], norm=cfg["norm"], out_size=cfg["input_size"], g=g_dev)
                with torch.autocast(dev.type, dtype=torch.float16, enabled=cfg["amp"]):
                    logits = model(x)
                loss = F.cross_entropy(logits.float(), yb[c:c + micro], weight=weight,
                                       label_smoothing=cfg.get("label_smoothing", 0.0)) * (len(yb[c:c + micro]) / len(yb))
                scaler.scale(loss).backward()
                batch_loss += loss.item()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(batch_loss)

        val_logits = evaluate_logits(model, val_split, cfg, dev)
        m = metrics.all_metrics(metrics.softmax(val_logits), val_split.labels)
        rec = {"epoch": ep + 1, "train_loss": float(np.mean(losses)), "val": m, "sec": time.time() - t0}
        history.append(rec)
        flag = ""
        if m["qwk"] > best_qwk:
            best_qwk = m["qwk"]
            torch.save(model.state_dict(), out / "best.pt")
            flag = " *"
        print(f"[train] ep {ep + 1:02d} loss {rec['train_loss']:.4f} val qwk {m['qwk']:.4f} "
              f"auc_ref {m['auc_referable']:.4f} ece {m['ece']:.4f} ({rec['sec']:.0f}s){flag}", flush=True)
        save_json(history, out / "history.json")

    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else 0.0
    save_json({"best_val_qwk": best_qwk, "train_minutes": (time.time() - t_start) / 60,
               "peak_gpu_mem_gb": peak}, out / "train_summary.json")
    return out
