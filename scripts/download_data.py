"""Download raw datasets with the Kaggle API into data/raw/<dataset>/.

    python scripts/download_data.py aptos idrid eyepacs

Needs ~/.kaggle/kaggle.json (Kaggle > Settings > Create New Token). For APTOS you must
also accept the competition rules once on kaggle.com. Sources, licences and citation
requirements are listed in DATA.md; read them before using the data.

Each download goes into its own new directory and is extracted there; the files are
treated as data only (nothing in them is executed).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
sys.path.insert(0, str(ROOT / "src"))

SOURCES = {
    # name: (kind, slug, optional file list)
    "aptos": ("competition", "aptos2019-blindness-detection", None),
    # IDRiD in its official folder layout (A segmentation, B grading, C localisation), CC BY 4.0, 1.0 GB
    "idrid": ("dataset", "aaryapatel98/indian-diabetic-retinopathy-image-dataset", None),
    # EyePACS 2015 train set resized to 1024 px (the original release is ~88 GB); 7.8 GB
    "eyepacs": ("dataset", "tanlikesmath/diabetic-retinopathy-resized", None),
}


def eyepacs_members(dest: Path):
    """Only extract the label CSVs and the sampled images of resized_train/ (test subset + DG partition)."""
    import pandas as pd
    from oculoguard.data import eyepacs_subset
    labels = dest / "trainLabels.csv"
    if not labels.exists():
        kaggle("datasets", "download", "-d", SOURCES["eyepacs"][1], "-f", "trainLabels.csv", "-p", str(dest))
    from oculoguard.data import eyepacs_dg_subset
    lab = pd.read_csv(labels)
    # locked 5k test subset + phase-2 patient-disjoint training partition (issue #9)
    keep = set(eyepacs_subset(lab)["image"].str.lower()) | set(eyepacs_dg_subset(lab)["image"].str.lower())

    def want(name: str) -> bool:
        p = Path(name)
        return p.suffix == ".csv" or (p.parent.name == "resized_train" and p.stem.lower() in keep)
    return want


MEMBER_FILTERS = {"eyepacs": eyepacs_members}


def kaggle(*args):
    exe = Path(sys.executable).with_name("kaggle.exe")
    cmd = [str(exe) if exe.exists() else "kaggle", *args]
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def fetch(name: str) -> None:
    kind, slug, files = SOURCES[name]
    dest = RAW / name
    dest.mkdir(parents=True, exist_ok=True)
    if kind == "competition":
        kaggle("competitions", "download", "-c", slug, "-p", str(dest))
    elif files:
        for f in files:
            kaggle("datasets", "download", "-d", slug, "-f", f, "-p", str(dest))
    else:
        kaggle("datasets", "download", "-d", slug, "-p", str(dest))
    want = MEMBER_FILTERS[name](dest) if name in MEMBER_FILTERS else (lambda _n: True)
    for z in dest.glob("*.zip"):
        print(f"extracting {z.name}")
        with zipfile.ZipFile(z) as zf:
            members = [m for m in zf.infolist() if not m.is_dir() and want(m.filename)]
            for m in members:  # refuse path traversal
                target = (dest / m.filename).resolve()
                if not str(target).startswith(str(dest.resolve()) + os.sep):
                    raise RuntimeError(f"unsafe path in archive: {m.filename}")
            zf.extractall(dest, members=members)
            print(f"  extracted {len(members)} of {len(zf.infolist())} entries")
        z.unlink()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+", choices=list(SOURCES))
    for n in ap.parse_args().datasets:
        fetch(n)
