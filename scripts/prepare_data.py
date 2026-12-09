"""Build preprocessed caches from raw downloads.

    python scripts/prepare_data.py aptos idrid messidor2 eyepacs [--size 256] [--variants crop clahe]

Raw data is expected under data/raw/<dataset>/ (see DATA.md). Each adapter returns a
DataFrame with columns: id, path, grade (-1 if unlabelled), split, plus any metadata.
Images are read, circularly cropped, resized and disc-masked (src/oculoguard/preprocess.py),
then stacked into data/processed/<dataset>/<variant>_<size>.npy.
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from oculoguard.data import DATA_DIR, PROC_DIR, eyepacs_subset, stratified_split  # noqa: E402
from oculoguard.preprocess import preprocess_file  # noqa: E402

RAW = DATA_DIR / "raw"
IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".JPG", ".PNG", ".TIF"}


def index_images(root: Path) -> dict[str, Path]:
    """Map lower-case file stem -> path for every image below root (first hit wins)."""
    out: dict[str, Path] = {}
    for p in sorted(root.rglob("*")):
        if p.suffix in IMG_EXT and p.is_file():
            out.setdefault(p.stem.lower(), p)
    return out


def find_csv(root: Path, *needles: str) -> Path:
    cands = [p for p in root.rglob("*.csv") if all(n.lower() in p.name.lower() for n in needles)]
    if not cands:
        raise FileNotFoundError(f"no csv matching {needles} under {root}")
    return sorted(cands, key=lambda p: len(str(p)))[0]


def attach_paths(df: pd.DataFrame, root: Path) -> pd.DataFrame:
    idx = index_images(root)
    df["path"] = [idx.get(str(i).lower()) for i in df["id"]]
    missing = df["path"].isna().sum()
    if missing:
        print(f"  warning: {missing} ids without an image file (dropped)")
    return df.dropna(subset=["path"]).reset_index(drop=True)


# ------------------------------------------------------------------ adapters
def aptos(root: Path) -> pd.DataFrame:
    tr = pd.read_csv(find_csv(root, "train"))
    tr = tr.rename(columns={"id_code": "id", "diagnosis": "grade"})
    tr["split"] = stratified_split(tr["grade"].values, seed=2019)
    parts = [tr[["id", "grade", "split"]]]
    try:
        te = pd.read_csv(find_csv(root, "test")).rename(columns={"id_code": "id"})
        if "diagnosis" not in te.columns:
            te["grade"], te["split"] = -1, "unlabeled"
            parts.append(te[["id", "grade", "split"]])
    except FileNotFoundError:
        pass
    return attach_paths(pd.concat(parts, ignore_index=True), root)


def idrid(root: Path) -> pd.DataFrame:
    """IDRiD 'B. Disease Grading': training (413) + testing (103) label CSVs, all used as external test."""
    root = sorted(p for p in root.rglob("*Disease Grading") if p.is_dir())[-1]  # innermost grading folder
    images = root / "1. Original Images"
    frames = []
    # The official training and testing sets are numbered independently (both contain
    # IDRiD_001 ... IDRiD_103), so paths must be resolved inside each split's own folder
    # and ids made unique (issue #6).
    for needle, folder in (("training", "a. Training Set"), ("testing", "b. Testing Set")):
        try:
            f = find_csv(root, "disease grading", needle)
        except FileNotFoundError:
            continue
        d = pd.read_csv(f)
        d = d.loc[:, ~d.columns.str.startswith("Unnamed")]
        d.columns = [c.strip() for c in d.columns]
        d = d.rename(columns={"Image name": "id", "Retinopathy grade": "grade", "Risk of macular edema": "dme_risk"})
        d = d.dropna(subset=["id"])
        d["source_split"] = needle
        d = attach_paths(d, images / folder)
        d["id"] = d["id"] + ("_test" if needle == "testing" else "")
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["grade"] = df["grade"].astype(int)
    df["split"] = "test"
    assert df["path"].is_unique and df["id"].is_unique, "IDRiD paths/ids must be unique"
    return df


def messidor2(root: Path) -> pd.DataFrame:
    """Messidor-2 with the adjudicated grades of Krause et al. (2018); ungradable images excluded."""
    f = find_csv(root, "messidor")
    d = pd.read_csv(f)
    d = d.rename(columns={"image_id": "id", "id_code": "id", "adjudicated_dr_grade": "grade", "diagnosis": "grade"})
    d["id"] = d["id"].astype(str).str.replace(r"\.(png|jpg|jpeg|tif|JPG)$", "", regex=True)
    if "adjudicated_gradable" in d.columns:
        n0 = len(d)
        d = d[d["adjudicated_gradable"] == 1]
        print(f"  dropped {n0 - len(d)} ungradable images")
    d = d.dropna(subset=["grade"])
    d["grade"] = d["grade"].astype(int)
    d["split"] = "test"
    return attach_paths(d, root)


def eyepacs(root: Path) -> pd.DataFrame:
    """EyePACS 2015 (Kaggle DR detection, 1024 px resized copy): stratified 5,000-image subset as external test."""
    labels = pd.read_csv(root / "trainLabels.csv")
    d = eyepacs_subset(labels).rename(columns={"image": "id", "level": "grade"})
    d["split"] = "test"
    return attach_paths(d, root / "resized_train")


def idrid_dg(root: Path) -> pd.DataFrame:
    """Phase 2 (issue #9): official IDRiD training set split 80/20 into train/val (stratified,
    image-level: no patient ids), official test set locked as 'test'."""
    df = idrid(root)
    tr = df["source_split"] == "training"
    split = stratified_split(df.loc[tr, "grade"].values, fracs=(0.8, 0.2, 0.0), seed=2026)
    df.loc[tr, "split"] = split
    df.loc[~tr, "split"] = "test"
    assert (df.loc[tr, "split"] != "test").all()
    return df


def eyepacs_dg(root: Path) -> pd.DataFrame:
    """Phase 2 (issue #9): patient-disjoint EyePACS training partition (train/val by patient)
    plus the locked phase-1 5k test subset as 'test'. Carries a patient column."""
    from oculoguard.data import eyepacs_dg_subset, eyepacs_patient
    labels = pd.read_csv(root / "trainLabels.csv")
    dg = eyepacs_dg_subset(labels)
    te = eyepacs_subset(labels).assign(split="test")
    te["patient"] = eyepacs_patient(te["image"])
    d = pd.concat([dg, te], ignore_index=True).rename(columns={"image": "id", "level": "grade"})
    assert d["id"].is_unique
    return attach_paths(d, root / "resized_train")


def synthetic(root: Path) -> pd.DataFrame:
    d = pd.read_csv(root / "labels.csv")
    return attach_paths(d, root)


RAW_FOLDER = {"idrid_dg": "idrid", "eyepacs_dg": "eyepacs"}  # phase-2 datasets reuse the raw downloads

ADAPTERS = {"aptos": aptos, "idrid": idrid, "messidor2": messidor2, "eyepacs": eyepacs,
            "idrid_dg": idrid_dg, "eyepacs_dg": eyepacs_dg,
            "synth_src": synthetic, "synth_ext": synthetic}


def _work(args):
    path, size, variant = args
    try:
        return preprocess_file(str(path), size, variant)
    except Exception as e:  # unreadable file -> black image, flagged in meta
        print(f"  error {path}: {e}")
        return None


def build(name: str, size: int, variants: list[str], workers: int) -> None:
    root = RAW / RAW_FOLDER.get(name, name)
    print(f"[prepare] {name} from {root}")
    df = ADAPTERS[name](root)
    out = PROC_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    for variant in variants:
        arr = np.lib.format.open_memmap(out / f"{variant}_{size}.npy", mode="w+", dtype=np.uint8,
                                        shape=(len(df), size, size, 3))
        ok = np.ones(len(df), bool)
        jobs = [(p, size, variant) for p in df["path"]]
        with ProcessPoolExecutor(workers) as ex:
            for i, img in enumerate(tqdm(ex.map(_work, jobs, chunksize=8), total=len(jobs), desc=variant)):
                if img is None:
                    ok[i] = False
                else:
                    arr[i] = img
        arr.flush()
        del arr
        df[f"ok_{variant}"] = ok
    df["path"] = df["path"].map(lambda p: str(Path(p).relative_to(RAW)))
    meta_f = out / "meta.csv"
    if meta_f.exists():  # adding a size/variant to an existing cache: same rows, merge ok_* columns
        old = pd.read_csv(meta_f)
        if list(old["id"].astype(str)) != list(df["id"].astype(str)):
            raise RuntimeError(f"{name}: image order differs from the existing meta.csv; refusing to overwrite")
        for c in old.columns:
            if c.startswith("ok_") and c not in df.columns:
                df[c] = old[c]
    df.to_csv(meta_f, index=False)
    print(f"  {len(df)} images; grade counts: {df['grade'].value_counts().sort_index().to_dict()}; "
          f"splits: {df['split'].value_counts().to_dict()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+", choices=list(ADAPTERS))
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--variants", nargs="+", default=["crop", "clahe"])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    for name in a.datasets:
        build(name, a.size, a.variants, a.workers)
