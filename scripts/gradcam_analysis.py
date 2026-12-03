"""Grad-CAM on correct vs wrong predictions, and where the evidence sits (centre / rim / outside).

    python scripts/gradcam_analysis.py runs/baseline_r50/seed0 [--max-per-set 400] [--examples 4]

Writes results/gradcam_<exp>.csv (per image), results/gradcam_<exp>_summary.md and
figures/gradcam_<exp>_<set>.png (example overlays: correct and wrong, external sets).
Explanations are computed for the predicted class.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from oculoguard import data, gpu_ops  # noqa: E402
from oculoguard.gradcam import cam_mass, gradcam, overlay  # noqa: E402
from oculoguard.predict import load_model  # noqa: E402
from oculoguard.utils import device, set_seed  # noqa: E402


def main(a):
    run = Path(a.run)
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    dev = device()
    set_seed(0)
    model = load_model(run, cfg, dev)
    exp = run.parent.name
    rows, examples = [], {}
    sets = [s for s in cfg["eval_sets"] if not s.endswith("/val")]
    for spec in sets:
        ds, sp = spec.split("/")
        try:
            split = data.load_split(ds, sp, cfg["cache_variant"], cfg["cache_size"], limit=a.max_per_set)
        except FileNotFoundError:
            continue
        for xb, yb, idx in data.iterate(split, 16, dev):
            x = gpu_ops.prepare_batch(xb, aug="none", norm=cfg["norm"], out_size=cfg["input_size"], g=None)
            cam, logits = gradcam(model, x.contiguous(memory_format=torch.channels_last))
            prob = logits.float().softmax(1).cpu().numpy()
            cam = cam.float().cpu().numpy()
            for j, i in enumerate(idx):
                pred, y = int(prob[j].argmax()), int(split.labels[i])
                r = {"set": spec, "id": split.meta["id"].iloc[i], "label": y, "pred": pred,
                     "correct": pred == y, "ref_correct": (prob[j, 2:].sum() >= 0.5) == (y >= 2),
                     "conf": float(prob[j].max()), **cam_mass(cam[j])}
                rows.append(r)
                key = (spec, "correct" if r["correct"] else "wrong")
                if len(examples.setdefault(key, [])) < a.examples and y >= 1:  # show DR cases, more informative
                    img = np.asarray(split.images[i])
                    small = torch.nn.functional.interpolate(
                        torch.from_numpy(img).permute(2, 0, 1)[None].float(), size=cam.shape[-2:], mode="area")[0]
                    examples[key].append((small.permute(1, 2, 0).byte().numpy(), cam[j], y, pred, r["conf"]))
        print(f"[gradcam] {spec}: {sum(1 for r in rows if r['set'] == spec)} images")

    df = pd.DataFrame(rows)
    (ROOT / "results").mkdir(exist_ok=True)
    df.to_csv(ROOT / "results" / f"gradcam_{exp}.csv", index=False)
    summ = df.groupby(["set", "correct"])[["centre", "rim", "outside"]].agg(["mean"]).round(3)
    summ.columns = [c[0] for c in summ.columns]
    summ["n"] = df.groupby(["set", "correct"]).size()
    (ROOT / "results" / f"gradcam_{exp}_summary.md").write_text(encoding="utf-8", data=
        "Fraction of Grad-CAM mass by region (uniform map: centre 0.567, rim 0.218, outside 0.215)\n\n"
        + summ.reset_index().to_markdown(index=False))
    print(summ)

    (ROOT / "figures").mkdir(exist_ok=True)
    for spec in sets:
        ok, bad = examples.get((spec, "correct"), []), examples.get((spec, "wrong"), [])
        n = max(len(ok), len(bad))
        if n == 0:
            continue
        f, axes = plt.subplots(2, n, figsize=(2.6 * n, 5.6), squeeze=False)
        for r, (lab, ex) in enumerate((("correct", ok), ("wrong", bad))):
            for c in range(n):
                ax = axes[r][c]
                ax.axis("off")
                if c < len(ex):
                    img, cam, y, pred, conf = ex[c]
                    ax.imshow(overlay(img, cam))
                    ax.set_title(f"{lab}: y={y} pred={pred}\np={conf:.2f}", fontsize=8)
        f.suptitle(f"Grad-CAM {exp} on {spec}", fontsize=10)
        f.tight_layout()
        f.savefig(ROOT / "figures" / f"gradcam_{exp}_{spec.replace('/', '_')}.png", dpi=130)
        plt.close(f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--max-per-set", type=int, default=400)
    ap.add_argument("--examples", type=int, default=4)
    main(ap.parse_args())
