"""Generate a tiny synthetic 'fundus' dataset for smoke tests (no real data needed).

Each image is an orange disc on black with vessel-like lines; the number of red/yellow
spots grows with the grade, so a model can learn something. 'synth_ext' uses a
different colour cast, blur and border to mimic a camera shift.

    python scripts/make_synthetic.py --n 300
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def make(rng, grade, shift: bool, size=512):
    img = np.zeros((size, size + 80, 3), np.uint8)  # non-square like real cameras
    c = (size // 2 + 40, size // 2)
    base = np.array([200, 90, 40]) if not shift else np.array([150, 110, 80])
    cv2.circle(img, c, size // 2 - 10, tuple(int(v) for v in base + rng.integers(-20, 20, 3)), -1)
    for _ in range(8):  # vessels
        pts = (np.cumsum(rng.normal(0, 18, (12, 2)), 0) + c).astype(np.int32)
        cv2.polylines(img, [pts], False, (120, 30, 20), 3)
    for _ in range(int(rng.poisson(1 + 6 * grade))):  # lesions
        r = rng.integers(0, size // 2 - 40)
        a = rng.uniform(0, 2 * np.pi)
        p = (int(c[0] + r * np.cos(a)), int(c[1] + r * np.sin(a)))
        col = (160, 0, 0) if rng.random() < 0.6 else (240, 220, 120)
        cv2.circle(img, p, int(rng.integers(3, 9)), col, -1)
    if shift:
        img = cv2.GaussianBlur(img, (0, 0), 1.5)
        cv2.putText(img, "CAM-2", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    noise = rng.normal(0, 6, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def main(n):
    for name, shift in (("synth_src", False), ("synth_ext", True)):
        root = RAW / name
        (root / "images").mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(0 if not shift else 1)
        grades = rng.choice(5, size=n, p=[0.45, 0.12, 0.25, 0.08, 0.10])
        rows = []
        for i, g in enumerate(grades):
            cv2.imwrite(str(root / "images" / f"img{i:04d}.png"), make(rng, g, shift)[..., ::-1])
            rows.append({"id": f"img{i:04d}", "grade": int(g)})
        df = pd.DataFrame(rows)
        if shift:
            df["split"] = "test"
        else:
            df["split"] = np.where(np.arange(n) % 10 < 7, "train", np.where(np.arange(n) % 10 < 8, "val", "test"))
        df.to_csv(root / "labels.csv", index=False)
        print(name, len(df))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    main(ap.parse_args().n)
