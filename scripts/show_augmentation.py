"""Figure: 'camera' augmentation samples of one image, before and after Ben Graham normalisation.
    python scripts/show_augmentation.py [dataset]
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

ds = sys.argv[1] if len(sys.argv) > 1 else "eyepacs"
split = data.load_split(ds, "labeled", "crop", 256)
img = torch.from_numpy(np.ascontiguousarray(split.images[3:4])).repeat(8, 1, 1, 1)
g = torch.Generator().manual_seed(0)
x = gpu_ops.to_float(img)
x = gpu_ops.photometric(x, "camera", g)
x = gpu_ops.geometric(x, 224, True, g)
ben = gpu_ops.ben_graham(x)
f, ax = plt.subplots(2, 8, figsize=(16, 4.4))
for i in range(8):
    ax[0, i].imshow(x[i].permute(1, 2, 0).numpy())
    ax[1, i].imshow(ben[i].permute(1, 2, 0).numpy())
    ax[0, i].axis("off")
    ax[1, i].axis("off")
ax[0, 0].set_title("camera-shift samples", loc="left", fontsize=10)
ax[1, 0].set_title("after Ben Graham", loc="left", fontsize=10)
f.tight_layout()
f.savefig(ROOT / "figures" / "augmentation_examples.png", dpi=100)
print("saved figures/augmentation_examples.png")
