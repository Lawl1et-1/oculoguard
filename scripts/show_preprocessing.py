"""Figure: raw crop / CLAHE / Ben Graham (GPU) for a few images of each dataset.
    python scripts/show_preprocessing.py aptos idrid eyepacs
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from oculoguard import data, gpu_ops  # noqa: E402

sets = sys.argv[1:] or ["aptos", "idrid", "eyepacs"]
rows = []
for ds in sets:
    crop = data.load_split(ds, "labeled", "crop", 256)
    cl = data.load_split(ds, "labeled", "clahe", 256)
    rng = np.random.default_rng(0)
    for i in rng.choice(len(crop), 2, replace=False):
        ben = gpu_ops.ben_graham(gpu_ops.to_float(torch.from_numpy(np.ascontiguousarray(crop.images[i:i + 1]))))[0]
        rows.append((f"{ds} grade {crop.labels[i]}", crop.images[i], cl.images[i], (ben.permute(1, 2, 0).numpy() * 255).astype(np.uint8)))
f, ax = plt.subplots(len(rows), 3, figsize=(7.5, 2.5 * len(rows)))
for r, (title, *ims) in enumerate(rows):
    for c, (im, name) in enumerate(zip(ims, ["circular crop", "CLAHE", "Ben Graham"])):
        ax[r, c].imshow(im)
        ax[r, c].axis("off")
        ax[r, c].set_title(f"{title}\n{name}" if c == 0 else name, fontsize=8)
f.tight_layout()
(ROOT / "figures").mkdir(exist_ok=True)
f.savefig(ROOT / "figures" / "preprocessing_examples.png", dpi=110)
print("saved figures/preprocessing_examples.png")
