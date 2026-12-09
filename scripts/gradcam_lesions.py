"""Does Grad-CAM land on lesions? Quantitative check with the IDRiD segmentation masks.

    python scripts/gradcam_lesions.py runs/baseline_r50/seed0 [runs/camera_aug_r50/seed0 ...]

IDRiD part A has 81 images with DR, and pixel masks for microaneurysms (MA), haemorrhages
(HE), hard exudates (EX), soft exudates (SE) and the optic disc (OD). The images go
through the same crop/resize as training. The masks get the identical geometric
transform. They are then dilated by 3 px at 224 px, because the Grad-CAM grid is only
7x7 and microaneurysms are 1-2 px wide.

Per image and model:
  lesion_mass  = share of Grad-CAM mass on the (dilated) lesion union
  lesion_area  = share of the field of view covered by the dilated lesion union
  enrichment   = lesion_mass / lesion_area   (1.0 = no better than a uniform map)
  od_mass, od_enrichment: the same for the optic disc (a common non-lesion hot spot)
  pointing     = whether the Grad-CAM maximum falls on a lesion
  pointing_chance = lesion_area (the hit rate of a random point in the FOV)
Grad-CAM is computed for the model's predicted class. All 81 images contain DR, so the
predicted class is a DR grade in most cases.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from oculoguard import gpu_ops  # noqa: E402
from oculoguard.gradcam import gradcam  # noqa: E402
from oculoguard.predict import load_model  # noqa: E402
from oculoguard.preprocess import clahe, crop_pad_resize, disc_mask, find_disc, load_rgb  # noqa: E402
from oculoguard.utils import device, set_seed  # noqa: E402

from oculoguard.data import DATA_DIR  # noqa: E402
SEG = next((DATA_DIR / "raw" / "idrid").rglob("A. Segmentation"))
LESIONS = {"MA": "1. Microaneurysms", "HE": "2. Haemorrhages", "EX": "3. Hard Exudates", "SE": "4. Soft Exudates"}


def load_items(cache_size: int, out_size: int):
    items = []
    for split in ("a. Training Set", "b. Testing Set"):
        for img_path in sorted((SEG / "1. Original Images" / split).glob("*.jpg")):
            stem = img_path.stem
            img = load_rgb(str(img_path))
            bbox = find_disc(img)
            crop = crop_pad_resize(img, bbox, cache_size) * disc_mask(cache_size)[..., None]
            gt = SEG / "2. All Segmentation Groundtruths" / split
            masks = {}
            for code, folder in list(LESIONS.items()) + [("OD", "5. Optic Disc")]:
                f = gt / folder / f"{stem}_{code}.tif"
                if f.exists():
                    m = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
                    m = crop_pad_resize((m > 0).astype(np.uint8), bbox, out_size, cv2.INTER_NEAREST)
                    masks[code] = m.astype(bool)
            items.append((stem, crop, masks))
    return items


def main(a):
    dev = device()
    set_seed(0)
    k = np.ones((7, 7), np.uint8)  # 3 px dilation
    rows = []
    for run in a.runs:
        run = Path(run)
        cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
        model = load_model(run, cfg, dev)
        items = load_items(cfg["cache_size"], cfg["input_size"])
        fov = cv2.resize(disc_mask(cfg["cache_size"]), (cfg["input_size"],) * 2, interpolation=cv2.INTER_NEAREST).astype(bool)
        for stem, crop, masks in items:
            img = clahe(crop) if cfg["cache_variant"] == "clahe" else crop
            xb = torch.from_numpy(np.ascontiguousarray(img))[None].to(dev)
            x = gpu_ops.prepare_batch(xb, aug="none", norm=cfg["norm"], out_size=cfg["input_size"], g=None)
            cam, logits = gradcam(model, x)
            cam = cam[0].float().cpu().numpy() * fov
            tot = cam.sum() + 1e-8
            les = np.zeros_like(fov)
            for code in LESIONS:
                if code in masks:
                    les |= masks[code]
            les = cv2.dilate(les.astype(np.uint8), k).astype(bool) & fov
            od = masks.get("OD", np.zeros_like(fov)) & fov
            area = les.sum() / fov.sum()
            peak = np.unravel_index(cam.argmax(), cam.shape)
            rows.append({"exp": run.parent.name, "seed": cfg["seed"], "image": stem,
                         "pred": int(logits.argmax()), "lesion_mass": cam[les].sum() / tot, "lesion_area": area,
                         "enrichment": (cam[les].sum() / tot) / max(area, 1e-8),
                         "od_mass": cam[od].sum() / tot, "od_area": od.sum() / fov.sum(),
                         "od_enrichment": (cam[od].sum() / tot) / max(od.sum() / fov.sum(), 1e-8),
                         "pointing": bool(les[peak]), "pointing_chance": area})
        print(f"[lesions] {run}: {len(items)} images")
    df = pd.DataFrame(rows)
    (ROOT / "results").mkdir(exist_ok=True)
    df.to_csv(ROOT / "results" / f"{a.out}.csv", index=False)
    summ = df.groupby("exp").agg(n=("image", "size"), lesion_mass=("lesion_mass", "mean"), lesion_area=("lesion_area", "mean"),
                                 enrichment_median=("enrichment", "median"), pointing=("pointing", "mean"),
                                 pointing_chance=("pointing_chance", "mean"), od_mass=("od_mass", "mean"),
                                 od_enrichment_median=("od_enrichment", "median")).round(3)
    (ROOT / "results" / f"{a.out}_summary.md").write_text(encoding="utf-8", data=(
        "Grad-CAM vs IDRiD lesion masks (81 images with DR; lesions dilated 3 px at 224 px). "
        "enrichment = CAM share on lesions / lesion share of FOV (1 = uniform map). "
        "pointing = CAM peak on a lesion; pointing_chance = expected hit rate of a random point.\n\n"
        + summ.reset_index().to_markdown(index=False)))
    print(summ)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="gradcam_lesions", help="results/<out>.csv and <out>_summary.md")
    main(ap.parse_args())
