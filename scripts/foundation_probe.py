"""Frozen-feature linear probes: retinal foundation model vs natural-image controls (issue #10).

    python scripts/foundation_probe.py --backbones vit_l_mae_in1k vit_l_in21k r50_in1k [retfound_cfp]

Backbones (all frozen; 224 px disc crops, ImageNet normalisation, mean-pooled patch tokens for ViTs)
  retfound_cfp   : RETFound MAE, colour fundus (YukunZhou/RETFound_mae_natureCFP). Gated: needs HF_TOKEN
                   (account + access form). CC BY-NC 4.0. Skipped with a message if unavailable.
  vit_l_mae_in1k : ViT-L/16 MAE on ImageNet-1k (timm vit_large_patch16_224.mae). RETFound starts from
                   this model, so it is the cleanest control: same architecture and objective,
                   natural instead of retinal pretraining images.
  vit_l_in21k    : ViT-L/16 supervised ImageNet-21k -> 1k (timm vit_large_patch16_224.augreg_in21k_ft_in1k).
  r50_in1k       : ResNet50 ImageNet-1k (the baseline's initialisation), frozen.
Probe
  StandardScaler + multinomial logistic regression trained on APTOS train features; C chosen on
  APTOS validation QWK (source only). Predictions are written as runs/probe_<backbone>/seed0/preds/none/*.npz
  (log-probabilities as logits), so scripts/analyze_phase2.py treats them like any other model.
Features are cached in data/features/<backbone>/<dataset>_<split>.npy.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from oculoguard import data, gpu_ops, metrics as M  # noqa: E402
from oculoguard.utils import RUNS_DIR, device, save_json, set_seed  # noqa: E402

SETS = [("aptos", "train"), ("aptos", "val"), ("aptos", "test"),
        ("idrid_dg", "trainval"), ("idrid_dg", "val"), ("idrid_dg", "test"),
        ("eyepacs_dg", "trainval"), ("eyepacs_dg", "val"), ("eyepacs_dg", "test")]
TIMM = {"vit_l_mae_in1k": "vit_large_patch16_224.mae", "vit_l_in21k": "vit_large_patch16_224.augreg_in21k_ft_in1k",
        "r50_in1k": "resnet50.tv2_in1k"}


def build(name: str):
    import timm
    if name == "retfound_cfp":
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise RuntimeError("RETFound weights are gated: set HF_TOKEN after requesting access (see DATA.md)")
        from huggingface_hub import hf_hub_download
        f = hf_hub_download("YukunZhou/RETFound_mae_natureCFP", "RETFound_mae_natureCFP.pth", token=token)
        m = timm.create_model("vit_large_patch16_224", pretrained=False, num_classes=0, global_pool="avg", fc_norm=False)
        import argparse
        # MAE training checkpoints may also store the run's argparse.Namespace; allow only that type
        # and keep weights_only=True (no arbitrary unpickling).
        torch.serialization.add_safe_globals([argparse.Namespace])
        sd = torch.load(f, map_location="cpu", weights_only=True)
        sd = sd.get("model", sd)
        sd = {k: v for k, v in sd.items() if not k.startswith(("head.", "decoder", "mask_token"))}
        missing, unexpected = m.load_state_dict(sd, strict=False)
        print(f"[probe] RETFound loaded; missing={missing} unexpected={unexpected[:5]}")
        return m
    # fc_norm=False: keep the checkpoint's final LayerNorm (MAE and AugReg ship `norm`, not `fc_norm`), then mean-pool tokens
    kw = {"global_pool": "avg", "fc_norm": False} if name.startswith("vit") else {}
    return timm.create_model(TIMM[name], pretrained=True, num_classes=0, **kw)


@torch.no_grad()
def extract(name: str, batch: int, limit=None, random_weights=False):
    dev = device()
    out_dir = data.DATA_DIR / "features" / (name + ("_random" if random_weights else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [(d, s) for d, s in SETS if not (out_dir / f"{d}_{s}.npy").exists() or limit]
    if not todo:
        return out_dir
    if random_weights:  # smoke test of the code path without gated weights
        import timm
        model = timm.create_model("vit_large_patch16_224", pretrained=False, num_classes=0, global_pool="avg", fc_norm=False)
    else:
        model = build(name)
    model = model.to(dev).eval()
    t0, n_img = time.time(), 0
    for d, s in todo:
        sp = data.load_split(d, s, "crop", 256, limit=limit)
        feats = []
        for xb, _, _ in data.iterate(sp, batch, dev):
            x = gpu_ops.prepare_batch(xb, aug="none", norm="imagenet", out_size=224, g=None)
            feats.append(model(x).float().cpu())
        np.save(out_dir / f"{d}_{s}.npy", torch.cat(feats).numpy())
        np.save(out_dir / f"{d}_{s}_labels.npy", sp.labels)
        np.save(out_dir / f"{d}_{s}_ids.npy", sp.meta["id"].astype(str).values)
        n_img += len(sp)
        print(f"[probe] {name} {d}/{s}: {len(sp)} images ({time.time() - t0:.0f}s)", flush=True)
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else 0
    save_json({"images": n_img, "seconds": time.time() - t0, "peak_gpu_mem_gb": peak}, out_dir / "extract_summary.json")
    return out_dir


def probe(name: str, feat_dir: Path, run_name: str):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    load = lambda d, s: (np.load(feat_dir / f"{d}_{s}.npy"), np.load(feat_dir / f"{d}_{s}_labels.npy"),  # noqa: E731
                         np.load(feat_dir / f"{d}_{s}_ids.npy", allow_pickle=True))
    xtr, ytr, _ = load("aptos", "train")
    xva, yva, _ = load("aptos", "val")
    sc = StandardScaler().fit(xtr)
    best = None
    for c in (0.001, 0.01, 0.1, 1.0):
        clf = LogisticRegression(C=c, max_iter=3000)
        clf.fit(sc.transform(xtr), ytr)
        q = M.qwk(yva, clf.predict(sc.transform(xva)))
        print(f"[probe] {name} C={c}: APTOS val QWK {q:.4f}")
        if best is None or q > best[0]:
            best = (q, c, clf)
    q, c, clf = best
    run = RUNS_DIR / run_name / "seed0"
    (run / "preds" / "none").mkdir(parents=True, exist_ok=True)
    save_json({"name": run_name, "seed": 0, "source": "aptos", "train_domains": ["aptos"], "backbone": name,
               "probe": "logistic regression", "C": c, "cache_variant": "crop", "cache_size": 256, "input_size": 224,
               "norm": "imagenet"}, run / "config.json")
    save_json({"best_val_qwk": q, "C": c}, run / "train_summary.json")
    (run / "best.pt").write_bytes(b"")  # marker so analysis treats it as a finished run (probe weights live in sklearn)
    for d, s in SETS:
        x, y, ids = load(d, s)
        logp = clf.predict_log_proba(sc.transform(x))
        full = np.full((len(y), 5), -1e9)
        full[:, clf.classes_] = logp
        np.savez_compressed(run / "preds" / "none" / f"{d}_{s}.npz", logits=full.astype(np.float32), labels=y, ids=ids)
    print(f"[probe] {run_name}: C={c}, APTOS val QWK {q:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="+", default=["vit_l_mae_in1k", "vit_l_in21k", "r50_in1k", "retfound_cfp"])
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--smoke", action="store_true", help="random ViT-L weights, 32 images per set")
    a = ap.parse_args()
    set_seed(0)
    for b in a.backbones:
        try:
            if a.smoke:
                fd = extract(b, a.batch, limit=32, random_weights=True)
                print(f"[probe] smoke features ok: {sorted(p.name for p in fd.glob('*.npy'))[:3]}")
                continue
            fd = extract(b, a.batch)
            probe(b, fd, f"probe_{b}")
        except RuntimeError as e:
            print(f"[probe] SKIP {b}: {e}")
