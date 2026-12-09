"""Build the static Shift Lab preview (issue #37) into docs/.

    python scripts/build_static_preview.py [--exp baseline_r50] [--out docs]
    python scripts/build_static_preview.py --page-only   # after editing app/static/index.html

The preview is the live demo page (app/static/index.html) with precomputed readings: it needs no
server and contains no model weights. Every reading is produced by the live demo's own API
(app/demo.py, called in-process through FastAPI's TestClient), so the numbers and images are exactly
what `python app/demo.py` shows for the same photo and camera.

Photos: IDRiD official test set only (CC BY 4.0; attribution in docs/ATTRIBUTION.md and on the page).
One photo per grade 0-4, chosen with a fixed seed. APTOS and EyePACS images are never written: their
competition terms do not allow redistribution.
Readings: the unchanged photo, plus each camera setting on its own at the 4 other positions of a
5-step slider (1 + 6 x 4 = 25 readings per photo). Runs on the CPU, takes a few minutes.
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")          # CPU, like the live demo's default
sys.path.insert(0, str(ROOT / "app"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import demo  # noqa: E402  (the live demo: same models, same camera simulation, same API)

# 5 evenly spaced slider positions per setting (min..max of the live sliders); the default is one of them
LEVELS = {
    "blur": [0.0, 1.0, 2.0, 3.0, 4.0],
    "resolution": [0.15, 0.3625, 0.575, 0.7875, 1.0],
    "exposure": [-1.5, -0.75, 0.0, 0.75, 1.5],
    "warmth": [-1.0, -0.5, 0.0, 0.5, 1.0],
    "noise": [0.0, 0.03, 0.06, 0.09, 0.12],
    "fov_cut": [0.0, 0.05, 0.1, 0.15, 0.2],
}
DEFAULT = {"blur": 0.0, "resolution": 1.0, "exposure": 0.0, "warmth": 0.0, "noise": 0.0, "fov_cut": 0.0}
JPEG_QUALITY = 80
SEED = 7


def idrid_photos():
    """One IDRiD official-test photo per grade 0-4 (fixed seed), as 256 px disc crops."""
    meta = pd.read_csv(demo.DATA / "processed" / "idrid" / "meta.csv")
    crops = np.load(demo.DATA / "processed" / "idrid" / "crop_256.npy", mmap_mode="r")
    test = np.where((meta["split"] == "test") & meta["id"].astype(str).str.endswith("_test"))[0]
    rng = np.random.default_rng(SEED)
    items = []
    for g in range(5):
        i = int(rng.choice(test[meta["grade"].values[test] == g]))
        items.append({"crop": np.asarray(crops[i]).copy(), "hospital": "idrid", "grade": g,
                      "source_id": str(meta["id"].iloc[i])})
    return items


def save_jpeg(data_url: str, path: Path) -> str:
    """Decode the API's data URL and store it as a smaller JPEG; returns the path used by the page."""
    raw = base64.b64decode(data_url.split(",", 1)[1])
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    assert ok
    path.write_bytes(buf.tobytes())
    return path.as_posix()


def cameras():
    yield "base", dict(DEFAULT)
    for key, levels in LEVELS.items():
        for i, v in enumerate(levels):
            if v != DEFAULT[key]:
                yield f"{key}:{i}", {**DEFAULT, key: v}


def preview_page() -> str:
    """The live page plus one local script tag that loads the precomputed readings."""
    page = (ROOT / "app" / "static" / "index.html").read_text(encoding="utf-8")
    marker = "<script>\nconst I18N ="
    assert page.count(marker) == 1, "could not find the main script in index.html"
    return page.replace(marker, '<script src="preview-data.js"></script>\n' + marker, 1)


def write_page(out: Path):
    """index.html, the bundled fonts (with their OFL texts) and .nojekyll for a static host (GitHub Pages)."""
    (out / "index.html").write_text(preview_page(), encoding="utf-8")
    if (out / "fonts").exists():
        shutil.rmtree(out / "fonts")
    shutil.copytree(ROOT / "app" / "static" / "fonts", out / "fonts")
    (out / ".nojekyll").write_text("", encoding="utf-8")


def main(a):
    out = (ROOT / a.out).resolve()
    if a.page_only:
        if not (out / "preview-data.js").exists():
            raise SystemExit(f"no previous build in {out}; run without --page-only first")
        write_page(out)
        print(f"[preview] page and fonts refreshed in {out}")
        return
    if out.exists():                      # a previous build is replaced; anything else is never deleted
        if any(out.iterdir()) and not (out / "preview-data.js").exists():
            raise SystemExit(f"{out} exists and is not a previous preview build; refusing to overwrite it")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    rel = lambda p: Path(os.path.relpath(p, out)).as_posix()  # noqa: E731

    photos = idrid_photos()
    ens = demo.Ensemble(a.exp, "cpu")
    client = TestClient(demo.build_app(ens, photos))
    meta = client.get("/api/meta").json()
    for g in meta["gallery"]:
        g["thumb"] = rel(save_jpeg(g["thumb"], out / "img" / "thumbs" / f"{g['id']}.jpg"))
    meta["gallery"] = [{k: g[k] for k in ("id", "hospital", "grade", "thumb")} for g in meta["gallery"]]

    readings = {}
    for g in meta["gallery"]:
        readings[g["id"]] = {}
        for key, cam in cameras():
            res = client.post("/api/analyse", json={"photo": g["id"], "camera": cam})
            res.raise_for_status()
            r = res.json()
            stem = key.replace(":", "-")
            r["images"] = {v: rel(save_jpeg(url, out / "img" / g["id"] / f"{stem}_{v}.jpg")) for v, url in r["images"].items()}
            r["mutual_info"] = round(r["mutual_info"], 7)
            r["shift"] = {h: {"q": [round(x, 7) for x in s["q"]], "pct": round(s["pct"], 5), "max": round(s["max"], 7)}
                          for h, s in r["shift"].items()}
            readings[g["id"]][key] = r
        print(f"[preview] {g['id']} (IDRiD grade {g['grade']}): {len(readings[g['id']])} readings", flush=True)

    data = {"built": dt.date.today().isoformat(), "exp": a.exp, "models": meta["models"],
            "sources": [{"id": f"g{i}", "idrid_id": p["source_id"], "grade": p["grade"]} for i, p in enumerate(photos)],
            "meta": meta, "levels": LEVELS, "readings": readings}
    (out / "preview-data.js").write_text(
        "// generated by scripts/build_static_preview.py; do not edit\nwindow.OG_PREVIEW = "
        + json.dumps(data, separators=(",", ":")) + ";\n", encoding="utf-8")

    write_page(out)

    ids = ", ".join(f"{s['idrid_id']} (grade {s['grade']})" for s in data["sources"])
    (out / "ATTRIBUTION.md").write_text(f"""# Static preview: attribution and licences

This folder is a **static preview** of the OculoGuard Shift Lab: readings for {len(photos)} photos,
computed in advance by `scripts/build_static_preview.py` ({data['built']}, models `{a.exp}`,
{meta['models']} seeds). It is a research prototype, not a medical device, and must not be used to
diagnose, screen or triage anyone. The live demo runs locally with `python app/demo.py`.

## Photos: IDRiD (CC BY 4.0)

All photos come from the **Indian Diabetic Retinopathy Image Dataset (IDRiD)**, official test set of
part B (Disease Grading): {ids}.

- Dataset: P. Porwal, S. Pachade, R. Kamble, M. Kokare, G. Deshmukh, V. Sahasrabuddhe, F. Meriaudeau,
  "Indian Diabetic Retinopathy Image Dataset (IDRiD)", IEEE DataPort, 2018. doi:10.21227/H25W98
- Paper: P. Porwal et al., "Indian Diabetic Retinopathy Image Dataset (IDRiD): A Database for Diabetic
  Retinopathy Screening Research", *Data* 3(3):25, 2018. doi:10.3390/data3030025
- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0),
  https://creativecommons.org/licenses/by/4.0/
- **Changes made:**
  - every photo was cropped to the retina and resized to 256 px;
  - the variants were altered by the simulated camera (defocus, resolution, exposure, colour cast,
    noise, field-of-view cut);
  - the "What the models see" images are contrast-normalised (Ben Graham);
  - the "Evidence" images overlay a Grad-CAM heat map.
- The dataset authors do not endorse this project.

No APTOS or EyePACS image is included. Their competition terms do not allow redistribution. The
"how unusual" plots only use summary statistics (quantiles of model disagreement) computed on those
test sets, not images.

## Fonts

Archivo and Atkinson Hyperlegible, SIL Open Font License 1.1, unmodified. See `fonts/OFL-*.txt` and
`THIRD_PARTY_NOTICES.md` at the repository root.

## Not included

No model weights, no training data and no uploaded photos. Nothing is sent anywhere: the page
makes no request outside its own folder.
""", encoding="utf-8")

    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    n = sum(len(v) for v in readings.values())
    print(f"[preview] {n} readings, {len(list(out.rglob('*.jpg')))} images, {size / 2**20:.1f} MB -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="baseline_r50")
    ap.add_argument("--out", default="docs")
    ap.add_argument("--page-only", action="store_true",
                    help="after editing app/static/index.html: refresh the page and fonts, keep the readings")
    main(ap.parse_args())
