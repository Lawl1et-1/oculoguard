"""Preprocessed image caches and splits.

Cache layout (written by scripts/prepare_data.py):
    data/processed/<dataset>/<variant>_<size>.npy   uint8 (N, size, size, 3), disc-masked
    data/processed/<dataset>/meta.csv               one row per image, same order:
        id, grade (0-4 ICDR, -1 = unlabelled), split, [age, sex, ...]

Splits
------
aptos    : labelled train.csv split 70/15/15 (train/val/test), stratified by grade,
           fixed seed; the 1,928 unlabelled competition test images get split='unlabeled'
           and are only used for self-supervised pretraining.
external : every labelled image has split='test' (nothing from these sets is ever
           used for training, model selection or hyper-parameter tuning).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
# Overridable so long suites can run from a git worktree while sharing one data folder.
DATA_DIR = Path(os.environ.get("OCULOGUARD_DATA_DIR", ROOT / "data"))
PROC_DIR = DATA_DIR / "processed"

NUM_CLASSES = 5
GRADE_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]


@dataclass
class Split:
    name: str            # e.g. "aptos/test"
    images: np.ndarray   # uint8 (N, H, W, 3), may be a memmap
    labels: np.ndarray   # int64 (N,), -1 for unlabelled
    meta: pd.DataFrame

    def __len__(self) -> int:
        return len(self.labels)


def cache_path(dataset: str, variant: str, size: int) -> Path:
    return PROC_DIR / dataset / f"{variant}_{size}.npy"


def load_split(dataset: str, split: str, variant: str = "crop", size: int = 256,
               limit: int | None = None, in_memory: bool = True) -> Split:
    meta = pd.read_csv(PROC_DIR / dataset / "meta.csv")
    arr = np.load(cache_path(dataset, variant, size), mmap_mode="r")
    if split == "all":
        idx = np.arange(len(meta))
    elif split == "labeled":
        idx = np.where(meta["grade"].values >= 0)[0]
    else:
        idx = np.where(meta["split"].values == split)[0]
    if f"ok_{variant}" in meta.columns:  # drop images that failed to decode
        idx = idx[meta[f"ok_{variant}"].values[idx].astype(bool)]
    if limit is not None and len(idx) > limit:
        # stratified-ish deterministic subset for smoke tests: interleave classes
        rng = np.random.default_rng(0)
        idx = np.sort(rng.choice(idx, size=limit, replace=False))
    images = np.ascontiguousarray(arr[idx]) if in_memory else arr[idx]
    sub = meta.iloc[idx].reset_index(drop=True)
    return Split(f"{dataset}/{split}", images, sub["grade"].values.astype(np.int64), sub)


def stratified_split(labels: np.ndarray, fracs=(0.7, 0.15, 0.15), seed: int = 2019) -> np.ndarray:
    """Return an array of 'train'/'val'/'test' strings, stratified by label."""
    rng = np.random.default_rng(seed)
    out = np.empty(len(labels), dtype=object)
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        n_tr = int(round(fracs[0] * len(idx)))
        n_va = int(round(fracs[1] * len(idx)))
        out[idx[:n_tr]] = "train"
        out[idx[n_tr:n_tr + n_va]] = "val"
        out[idx[n_tr + n_va:]] = "test"
    return out


def eyepacs_subset(labels: pd.DataFrame, n: int = 5000, seed: int = 2015) -> pd.DataFrame:
    """Stratified (proportional) random subset of the EyePACS 2015 training labels.

    `labels` has columns image, level. Used by both download and preparation so that
    exactly the same images are extracted and cached.
    """
    frac = n / len(labels)
    parts = [g.sample(n=max(1, round(frac * len(g))), random_state=seed) for _, g in labels.groupby("level")]
    return pd.concat(parts).sort_values("image").reset_index(drop=True)


def iterate(split: Split, batch_size: int, device, *, shuffle: bool = False,
            g: torch.Generator | None = None, drop_last: bool = False):
    """Yield (uint8 NHWC batch on device, labels on device, indices)."""
    n = len(split)
    order = torch.randperm(n, generator=g).numpy() if shuffle else np.arange(n)
    stop = n - (n % batch_size) if drop_last else n
    for s in range(0, stop, batch_size):
        idx = np.sort(order[s:s + batch_size]) if not shuffle else order[s:s + batch_size]
        xb = torch.from_numpy(np.ascontiguousarray(split.images[idx])).to(device, non_blocking=True)
        yb = torch.from_numpy(split.labels[idx]).to(device)
        yield xb, yb, idx
