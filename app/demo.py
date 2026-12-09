"""OculoGuard Shift Lab: local research demo (FastAPI + a hand-built page in app/static).

    python app/demo.py [--exp baseline_r50] [--device cpu] [--port 7861]

RESEARCH PROTOTYPE. NOT A MEDICAL DEVICE. NOT FOR DIAGNOSIS OR SCREENING.

Pick a real test photo from one of three hospitals (or upload one), put it through a fictional
"other camera" (colour cast, exposure, defocus, resolution, noise, cut-off field of view) and watch
five independently trained models react: grade probabilities, P(referable DR) against the threshold
frozen on APTOS validation, how unusual the models' disagreement is compared with each hospital's
test photos, what the network sees, and where its evidence is (Grad-CAM).

Endpoints (JSON): GET /api/meta, POST /api/upload, POST /api/analyse. Binds to 127.0.0.1 only.
"""
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import sys
import threading
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = Path(os.environ.get("OCULOGUARD_RUNS_DIR", ROOT / "runs"))
DATA = Path(os.environ.get("OCULOGUARD_DATA_DIR", ROOT / "data"))
STATIC = Path(__file__).resolve().parent / "static"

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))
from oculoguard import gpu_ops  # noqa: E402
from oculoguard import metrics as M  # noqa: E402
from oculoguard.gradcam import gradcam  # noqa: E402
from oculoguard.models import predict_logits  # noqa: E402
from oculoguard.predict import load_model  # noqa: E402
from oculoguard.preprocess import circular_crop, clahe  # noqa: E402

HOSPITALS = {"aptos": "APTOS, Aravind Eye Hospital, India", "idrid": "IDRiD, Nanded, India", "eyepacs": "EyePACS, USA"}
GRADES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]


# ----------------------------------------------------------------------------- model
class Ensemble:
    def __init__(self, exp: str, dev: str):
        self.dev = torch.device(dev)
        runs = sorted((RUNS / exp).glob("seed*/best.pt"))
        if not runs:
            raise SystemExit(f"no trained model under {RUNS / exp}")
        self.cfg = json.loads((runs[0].parent / "config.json").read_text(encoding="utf-8"))
        self.models = [load_model(r.parent, json.loads((r.parent / "config.json").read_text(encoding="utf-8")), self.dev)
                       for r in runs]
        self.threshold, self.ref = self._reference(runs)
        self.lock = threading.Lock()

    def _reference(self, runs):
        """Referable threshold (90% sensitivity on APTOS val) and per-hospital disagreement distributions."""
        def members(name):
            files = [r.parent / "preds" / "none" / f"{name}.npz" for r in runs]
            if not all(f.exists() for f in files):
                return None, None
            zs = [np.load(f, allow_pickle=True) for f in files]
            return np.stack([M.softmax(z["logits"]) for z in zs]), zs[0]["labels"]
        thr = 0.5
        pv, yv = members(f"{self.cfg['source']}_val")
        if pv is not None:
            sc = np.sort(pv.mean(0)[yv >= 2, 2:].sum(1))
            thr = float(sc[int(np.floor(0.10 * len(sc)))])
        ref = {}
        for key, name in (("aptos", "aptos_test"), ("idrid", "idrid_test"), ("eyepacs", "eyepacs_test")):
            p, _ = members(name)
            if p is not None:
                ref[key] = M.uncertainty_scores(p.mean(0), p)["mutual_info"]
        return thr, ref

    @torch.no_grad()
    def __call__(self, crop: np.ndarray):
        img = clahe(crop) if self.cfg["cache_variant"] == "clahe" else crop
        with self.lock:
            xb = torch.from_numpy(np.ascontiguousarray(img))[None].to(self.dev)
            x = gpu_ops.prepare_batch(xb, aug="none", norm=self.cfg["norm"], out_size=self.cfg["input_size"], g=None)
            members = np.stack([predict_logits(m, x)[0].float().softmax(1).cpu().numpy()[0] for m in self.models])
            cam, _ = gradcam(self.models[0], x, target=torch.tensor([int(members.mean(0).argmax())], device=self.dev))
            seen = gpu_ops.ben_graham(gpu_ops.geometric(gpu_ops.to_float(xb), self.cfg["input_size"], False, None))
        seen = (seen[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        return members, cam[0].float().cpu().numpy(), seen


# ----------------------------------------------------------------------------- camera simulator
def simulate(crop, warmth=0.0, exposure=0.0, blur=0.0, resolution=1.0, noise=0.0, fov_cut=0.0, seed=0):
    """A fictional 'other camera' applied to a 256 px disc crop (uint8 RGB). All neutral = identity."""
    x = crop.astype(np.float32) / 255
    mask = (crop.max(-1, keepdims=True) > 10).astype(np.float32)
    if warmth:
        x = x * np.array([1 + 0.25 * warmth, 1.0, 1 - 0.25 * warmth], np.float32)
    if exposure:
        x = x * (2.0 ** exposure)
    x = np.clip(x, 0, 1)
    if blur > 0:
        x = cv2.GaussianBlur(x, (0, 0), blur)
    if resolution < 1.0:
        s = max(16, int(round(256 * resolution)))
        x = cv2.resize(cv2.resize(x, (s, s), interpolation=cv2.INTER_AREA), (256, 256), interpolation=cv2.INTER_LINEAR)
    if noise > 0:
        x = x + np.random.default_rng(seed).normal(0, noise, x.shape).astype(np.float32)
    x = np.clip(x, 0, 1) * mask
    if fov_cut > 0:
        c = int(round(fov_cut * 256))
        x[:c], x[256 - c:] = 0, 0
    return (x * 255).astype(np.uint8)


def evidence_overlay(photo: np.ndarray, cam: np.ndarray) -> np.ndarray:
    """Grad-CAM drawn in fundus orange over a desaturated photo (no rainbow colormap)."""
    small = cv2.resize(photo, cam.shape[::-1], interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    gray = small.mean(-1, keepdims=True) * 0.55 + 0.05
    base = np.repeat(gray, 3, -1)
    heat = np.clip(cam, 0, 1)[..., None]
    orange, hot = np.array([0.91, 0.39, 0.11]), np.array([1.0, 0.93, 0.78])
    colour = orange * (1 - heat ** 2) + hot * heat ** 2
    a = np.clip(heat * 1.15, 0, 0.9)
    out = base * (1 - a) + colour * a
    disc = (small.max(-1, keepdims=True) > 0.04)
    return (np.clip(out * disc, 0, 1) * 255).astype(np.uint8)


def to_data_url(rgb: np.ndarray, size: int | None = None, fmt: str = ".png") -> str:
    if size:
        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(fmt, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    mime = "image/png" if fmt == ".png" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(buf.tobytes()).decode()


# ----------------------------------------------------------------------------- gallery
def load_gallery(per_set: int = 4):
    items = []
    rng = np.random.default_rng(7)
    for key in ("aptos", "idrid", "eyepacs"):
        mf, cf = DATA / "processed" / key / "meta.csv", DATA / "processed" / key / "crop_256.npy"
        if not (mf.exists() and cf.exists()):
            continue
        meta = pd.read_csv(mf)
        arr = np.load(cf, mmap_mode="r")
        idx = np.where((meta["split"] == "test") & (meta["grade"] >= 0))[0]
        if key == "idrid":  # official test set only
            idx = idx[meta["id"].astype(str).str.endswith("_test").values[idx]]
        pick = list(rng.choice(idx[meta["grade"].values[idx] == 0], 1, replace=False))
        pick += list(rng.choice(idx[meta["grade"].values[idx] >= 2], per_set - 1, replace=False))
        for i in pick:
            items.append({"crop": np.asarray(arr[i]).copy(), "hospital": key, "grade": int(meta["grade"].iloc[i])})
    return items


# ----------------------------------------------------------------------------- API
class Camera(BaseModel):
    warmth: float = Field(0.0, ge=-1, le=1)
    exposure: float = Field(0.0, ge=-1.5, le=1.5)
    blur: float = Field(0.0, ge=0, le=4)
    resolution: float = Field(1.0, ge=0.15, le=1.0)
    noise: float = Field(0.0, ge=0, le=0.12)
    fov_cut: float = Field(0.0, ge=0, le=0.2)


class AnalyseRequest(BaseModel):
    photo: str                      # "g<index>" (gallery) or "u<token>" (upload)
    camera: Camera = Camera()


class UploadRequest(BaseModel):
    data_url: str


def build_app(ens: Ensemble, gallery) -> FastAPI:
    app = FastAPI(title="OculoGuard Shift Lab", docs_url=None, redoc_url=None)
    uploads: dict[str, np.ndarray] = {}

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    # bundled fonts (SIL OFL 1.1): the page makes no request outside this server
    mimetypes.add_type("font/ttf", ".ttf")  # not registered by default on Windows
    app.mount("/fonts", StaticFiles(directory=STATIC / "fonts"), name="fonts")

    @app.get("/api/meta")
    def meta():
        return {"threshold": ens.threshold, "models": len(ens.models), "grades": GRADES, "hospitals": HOSPITALS,
                "gallery": [{"id": f"g{i}", "hospital": g["hospital"], "grade": g["grade"],
                             "thumb": to_data_url(g["crop"], 112, ".jpg")} for i, g in enumerate(gallery)]}

    @app.post("/api/upload")
    def upload(req: UploadRequest):
        try:
            raw = base64.b64decode(req.data_url.split(",", 1)[-1])
            bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError
        except Exception:
            raise HTTPException(400, "That file could not be read as an image. Use a JPEG or PNG fundus photo.")
        if len(uploads) > 20:
            uploads.pop(next(iter(uploads)))
        token = uuid.uuid4().hex[:12]
        uploads[token] = circular_crop(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), 256)
        return {"photo": f"u{token}"}

    @app.post("/api/analyse")
    def analyse(req: AnalyseRequest):
        if req.photo.startswith("g") and req.photo[1:].isdigit() and int(req.photo[1:]) < len(gallery):
            item = gallery[int(req.photo[1:])]
            crop, hospital, grade = item["crop"], item["hospital"], item["grade"]
        elif req.photo.startswith("u") and req.photo[1:] in uploads:
            crop, hospital, grade = uploads[req.photo[1:]], None, None
        else:
            raise HTTPException(404, "Unknown photo. Pick one from the tray or upload it again.")
        c = req.camera
        shifted = simulate(crop, c.warmth, c.exposure, c.blur, c.resolution, c.noise, c.fov_cut)
        members, cam, seen = ens(shifted)
        p = members.mean(0)
        mi = float(M.uncertainty_scores(p[None], members[:, None, :])["mutual_info"][0])
        shift = {k: {"q": [float(x) for x in np.quantile(v, [0.1, 0.25, 0.5, 0.75, 0.9])],
                     "pct": float((v < mi).mean()), "max": float(np.quantile(v, 0.995))} for k, v in ens.ref.items()}
        return {"hospital": hospital, "true_grade": grade,
                "members": members.round(5).tolist(), "mean": p.round(5).tolist(),
                "p_referable": float(p[2:].sum()), "members_referable": members[:, 2:].sum(1).round(5).tolist(),
                "threshold": ens.threshold, "mutual_info": mi, "shift": shift,
                "images": {"photo": to_data_url(shifted, None, ".jpg"), "seen": to_data_url(seen, 256, ".jpg"),
                           "evidence": to_data_url(evidence_overlay(shifted, cam), 256, ".jpg")}}
    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="baseline_r50")
    ap.add_argument("--device", default="cpu", help="cpu (default, never competes with training) or cuda")
    ap.add_argument("--port", type=int, default=7861)
    ap.add_argument("--runs-dir", default=None)
    ap.add_argument("--data-dir", default=None)
    a = ap.parse_args()
    if a.runs_dir:
        RUNS = Path(a.runs_dir)
    if a.data_dir:
        DATA = Path(a.data_dir)
    if a.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import uvicorn
    ens = Ensemble(a.exp, a.device)
    uvicorn.run(build_app(ens, load_gallery()), host="127.0.0.1", port=a.port, log_level="warning")
