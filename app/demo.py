"""OculoGuard · Clinic Shift Lab (Gradio).

    python app/demo.py [--exp baseline_r50] [--device cpu] [--port 7860]

RESEARCH PROTOTYPE. NOT A MEDICAL DEVICE. NOT FOR DIAGNOSIS OR SCREENING.

Pick a real test image from one of the three hospitals (or upload one), then "move it to another
clinic" with the camera simulator (colour cast, exposure, blur, resolution, noise, truncated field
of view) and watch the ensemble react:
  - grade probabilities, with every ensemble member drawn as its own tick,
  - P(referable DR) against the operating threshold frozen on APTOS validation (90% sensitivity),
  - a shift-o-meter: where this image's ensemble disagreement falls among the APTOS / IDRiD /
    EyePACS test distributions,
  - what the network actually sees (Ben-normalised input) and Grad-CAM.

Paths can be redirected with OCULOGUARD_RUNS_DIR / OCULOGUARD_DATA_DIR (e.g. from a git worktree).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("GRADIO_TEMP_DIR", str(ROOT / ".cache" / "gradio"))  # uploads off the system drive (#3)
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
RUNS = Path(os.environ.get("OCULOGUARD_RUNS_DIR", ROOT / "runs"))
DATA = Path(os.environ.get("OCULOGUARD_DATA_DIR", ROOT / "data"))

import cv2  # noqa: E402
import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))
from oculoguard import gpu_ops  # noqa: E402
from oculoguard import metrics as M  # noqa: E402
from oculoguard.data import GRADE_NAMES  # noqa: E402
from oculoguard.gradcam import gradcam, overlay  # noqa: E402
from oculoguard.models import predict_logits  # noqa: E402
from oculoguard.predict import load_model  # noqa: E402
from oculoguard.preprocess import circular_crop, clahe  # noqa: E402

SETS = {"aptos": ("APTOS · India", "#E8A33D"), "idrid": ("IDRiD · India", "#3DBFA8"), "eyepacs": ("EyePACS · USA", "#7E9CF0")}
GRADE_SHORT = ["No DR", "Mild", "Moderate", "Severe", "Prolif."]


# ----------------------------------------------------------------------------- model
class Ensemble:
    def __init__(self, exp: str, dev: str):
        self.dev = torch.device(dev)
        runs = sorted((RUNS / exp).glob("seed*/best.pt"))
        if not runs:
            raise SystemExit(f"no trained model under {RUNS / exp}")
        self.cfg = json.loads((runs[0].parent / "config.json").read_text(encoding="utf-8"))
        self.models = []
        for r in runs:
            cfg = json.loads((r.parent / "config.json").read_text(encoding="utf-8"))
            m = load_model(r.parent, cfg, self.dev)
            self.models.append(m)
        self.seeds = [int(r.parent.name[4:]) for r in runs]
        self.threshold, self.ref = self._reference(runs)

    def _reference(self, runs):
        """Referable threshold (90% sensitivity on APTOS val) and per-set disagreement distributions."""
        def members(split):
            files = [r.parent / "preds" / "none" / f"{split}.npz" for r in runs]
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
        for key, split in (("aptos", "aptos_test"), ("idrid", "idrid_test"), ("eyepacs", "eyepacs_test")):
            p, _ = members(split)
            if p is not None:
                ref[key] = M.uncertainty_scores(p.mean(0), p)["mutual_info"]
        return thr, ref

    @torch.no_grad()
    def __call__(self, crop: np.ndarray):
        img = clahe(crop) if self.cfg["cache_variant"] == "clahe" else crop
        xb = torch.from_numpy(np.ascontiguousarray(img))[None].to(self.dev)
        x = gpu_ops.prepare_batch(xb, aug="none", norm=self.cfg["norm"], out_size=self.cfg["input_size"], g=None)
        members = np.stack([predict_logits(m, x)[0].float().softmax(1).cpu().numpy()[0] for m in self.models])
        cam, _ = gradcam(self.models[0], x, target=torch.tensor([int(members.mean(0).argmax())], device=self.dev))
        seen = gpu_ops.ben_graham(gpu_ops.geometric(gpu_ops.to_float(xb), self.cfg["input_size"], False, None))
        seen = (seen[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        return members, cam[0].float().cpu().numpy(), seen


# ----------------------------------------------------------------------------- camera simulator
def simulate(crop, warmth, exposure, blur, resolution, noise, fov_cut, seed=0):
    """Apply a fictional 'other camera' to a 256 px disc crop (uint8 RGB). All neutral = identity."""
    x = crop.astype(np.float32) / 255
    mask = (crop.max(-1, keepdims=True) > 10).astype(np.float32)
    if warmth:  # colour temperature: +warm (red up, blue down), -cool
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


# ----------------------------------------------------------------------------- gallery
def load_gallery(per_set: int = 4):
    items = []
    rng = np.random.default_rng(7)
    for key, sp in (("aptos", "test"), ("idrid", "test"), ("eyepacs", "test")):
        mf, cf = DATA / "processed" / key / "meta.csv", DATA / "processed" / key / "crop_256.npy"
        if not (mf.exists() and cf.exists()):
            continue
        meta = pd.read_csv(mf)
        arr = np.load(cf, mmap_mode="r")
        idx = np.where((meta["split"] == sp) & (meta["grade"] >= 0))[0]
        if key == "idrid":  # official test set only
            idx = idx[meta["id"].astype(str).str.endswith("_test").values[idx]]
        # one no-DR image, then DR images: more interesting to play with
        pick = list(rng.choice(idx[meta["grade"].values[idx] == 0], 1, replace=False))
        pick += list(rng.choice(idx[meta["grade"].values[idx] >= 2], per_set - 1, replace=False))
        for i in pick:
            items.append((np.asarray(arr[i]).copy(), f"{SETS[key][0]} · true grade {int(meta['grade'].iloc[i])}", key, int(meta["grade"].iloc[i])))
    return items


# ----------------------------------------------------------------------------- readout (HTML/SVG)
def readout_html(members, threshold, ref, origin, true_grade):
    p = members.mean(0)
    pred = int(p.argmax())
    p_ref = float(p[2:].sum())
    p_ref_members = members[:, 2:].sum(1)
    mi = float(M.uncertainty_scores(p[None], members[:, None, :])["mutual_info"][0])

    # 1. grade bars with member ticks
    rows = []
    for g in range(5):
        ticks = "".join(f'<span class="tick" style="left:{100 * members[k, g]:.1f}%"></span>' for k in range(len(members)))
        win = " win" if g == pred else ""
        rows.append(f'<div class="grow{win}"><span class="glab">{g} · {GRADE_SHORT[g]}</span>'
                    f'<span class="gbar"><span class="gfill" style="width:{100 * p[g]:.1f}%"></span>{ticks}</span>'
                    f'<span class="gval">{100 * p[g]:.0f}%</span></div>')
    truth = f'<span class="truth">true grade {true_grade}</span>' if true_grade is not None else ""

    # 2. referable gauge (semicircle)
    def arc_point(v, r=78):
        a = np.pi * (1 - v)
        return 100 + r * np.cos(a), 96 - r * np.sin(a)
    tx, ty = arc_point(threshold, 88)
    tx2, ty2 = arc_point(threshold, 66)
    nx, ny = arc_point(min(max(p_ref, 0.0), 1.0), 70)
    member_dots = "".join('<circle cx="{:.1f}" cy="{:.1f}" r="3" class="mdot"/>'.format(*arc_point(v, 84)) for v in p_ref_members)
    over = p_ref >= threshold
    gauge = f'''<svg viewBox="0 0 200 112" class="gauge">
      <path d="M22 96 A78 78 0 0 1 178 96" class="track"/>
      <path d="M22 96 A78 78 0 0 1 {arc_point(p_ref)[0]:.1f} {arc_point(p_ref)[1]:.1f}" class="fill {'hot' if over else ''}"/>
      <line x1="{tx:.1f}" y1="{ty:.1f}" x2="{tx2:.1f}" y2="{ty2:.1f}" class="thr"/>
      {member_dots}
      <line x1="100" y1="96" x2="{nx:.1f}" y2="{ny:.1f}" class="needle"/><circle cx="100" cy="96" r="4" class="hub"/>
      <text x="100" y="84" class="gnum">{100 * p_ref:.0f}%</text>
      <text x="22" y="110" class="gend">0</text><text x="178" y="110" class="gend" text-anchor="end">1</text>
    </svg>'''
    verdict = ("above the APTOS operating threshold → would be flagged as referable" if over
               else "below the APTOS operating threshold → would not be flagged")

    # 3. shift-o-meter: strip plots of reference disagreement per set + this image
    lo, hi = 1e-5, max(0.3, max(float(np.quantile(v, 0.995)) for v in ref.values()) if ref else 0.3)
    def xpos(v):
        return 4 + 92 * (np.log10(max(v, lo)) - np.log10(lo)) / (np.log10(hi) - np.log10(lo))
    strips = []
    for k, v in ref.items():
        name, col = SETS[k]
        qs = np.quantile(v, [0.1, 0.25, 0.5, 0.75, 0.9])
        pct = 100 * float((v < mi).mean())
        strips.append(f'''<div class="srow"><span class="sname" style="color:{col}">{name}</span>
          <span class="strip"><span class="whisk" style="left:{xpos(qs[0]):.1f}%;width:{xpos(qs[4]) - xpos(qs[0]):.1f}%;background:{col}33"></span>
          <span class="box" style="left:{xpos(qs[1]):.1f}%;width:{xpos(qs[3]) - xpos(qs[1]):.1f}%;background:{col}"></span>
          <span class="med" style="left:{xpos(qs[2]):.1f}%"></span>
          <span class="you" style="left:{xpos(mi):.1f}%"></span></span>
          <span class="spct">more uncertain than {pct:.0f}%</span></div>''')
    a_pct = 100 * float((ref["aptos"] < mi).mean()) if "aptos" in ref else None
    flag = ""
    if a_pct is not None:
        flag = ('<div class="flag bad">⚠ disagreement above 90% of in-domain (APTOS) images. Treat as unreliable.</div>' if a_pct > 90
                else '<div class="flag ok">Disagreement in the in-domain range. This does <b>not</b> mean the answer is right: on EyePACS the models are often confidently wrong.</div>')
    origin_chip = f'<span class="chip" style="border-color:{SETS[origin][1]};color:{SETS[origin][1]}">{SETS[origin][0]}</span>' if origin in SETS else '<span class="chip">uploaded image</span>'

    return f'''<div class="readout">
      <div class="card"><div class="ctitle">Grade probabilities {origin_chip}{truth}</div>
        <div class="sub">bar = ensemble mean · ticks = the {len(members)} models individually</div>{"".join(rows)}</div>
      <div class="card"><div class="ctitle">Referable DR (grade ≥ 2)</div>{gauge}
        <div class="sub">red mark = threshold frozen on APTOS validation ({threshold:.2f}, 90% sensitivity there) · dots = models</div>
        <div class="verdict {'hot' if over else ''}">{verdict}</div></div>
      <div class="card"><div class="ctitle">Shift-o-meter <span class="mi">disagreement (mutual information) = {mi:.4f}</span></div>
        <div class="sub">box = middle 50% of each hospital's test images · white line = this image</div>{"".join(strips)}{flag}</div>
    </div>'''


CSS = """
:root { --bg:#0B1320; --panel:#111C2E; --ink:#E9EEF6; --mut:#8C9AB3; --amber:#E8A33D; --hot:#F2545B; }
.gradio-container { background: radial-gradient(1200px 600px at 15% -10%, #1B2A44 0%, var(--bg) 55%) !important; color: var(--ink); font-family: 'Inter', system-ui, sans-serif; max-width: 1380px !important; }
#hero { padding: 18px 6px 4px; }
#hero h1 { font-size: 30px; letter-spacing: .2px; margin: 0; color: var(--ink); font-weight: 700; }
#hero h1 span { color: var(--amber); }
#hero p { color: var(--mut); margin: 6px 0 0; font-size: 14.5px; max-width: 920px; }
#warn { background: #2A1618; border: 1px solid #5A2A2E; color: #F6C9CC; border-radius: 10px; padding: 8px 14px; font-size: 13px; }
.panel { background: var(--panel) !important; border: 1px solid #1F2E48 !important; border-radius: 14px !important; }
.readout { display: grid; gap: 12px; }
.card { background: #0E1828; border: 1px solid #1F2E48; border-radius: 12px; padding: 12px 14px; }
.ctitle { font-weight: 650; font-size: 14px; color: var(--ink); display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
.sub { color: var(--mut); font-size: 11.5px; margin: 2px 0 8px; }
.chip { border: 1px solid #44526b; border-radius: 99px; padding: 1px 8px; font-size: 11px; font-weight: 500; color: var(--mut); }
.truth { font-size: 11px; color: var(--mut); font-weight: 500; }
.grow { display: grid; grid-template-columns: 92px 1fr 40px; align-items: center; gap: 8px; margin: 5px 0; font-size: 12.5px; color: var(--mut); }
.grow.win { color: var(--ink); font-weight: 650; }
.gbar { position: relative; height: 14px; background: #1A273D; border-radius: 7px; }
.gfill { position: absolute; left: 0; top: 0; bottom: 0; background: linear-gradient(90deg, #8B5A1A, var(--amber)); border-radius: 7px; }
.grow.win .gfill { background: linear-gradient(90deg, #C47A1F, #FFC56B); }
.tick { position: absolute; top: -3px; width: 2px; height: 20px; background: #E9EEF6; opacity: .75; transform: translateX(-1px); border-radius: 1px; }
.gval { text-align: right; font-variant-numeric: tabular-nums; }
.gauge { width: 100%; max-width: 300px; display: block; margin: 0 auto; }
.gauge .track { fill: none; stroke: #1A273D; stroke-width: 14; stroke-linecap: round; }
.gauge .fill { fill: none; stroke: var(--amber); stroke-width: 14; stroke-linecap: round; }
.gauge .fill.hot { stroke: var(--hot); }
.gauge .thr { stroke: var(--hot); stroke-width: 3; }
.gauge .needle { stroke: var(--ink); stroke-width: 2.5; stroke-linecap: round; }
.gauge .hub { fill: var(--ink); }
.gauge .mdot { fill: #E9EEF6; opacity: .8; }
.gauge .gnum { fill: var(--ink); font-size: 22px; font-weight: 700; text-anchor: middle; }
.gauge .gend { fill: var(--mut); font-size: 9px; }
.verdict { text-align: center; font-size: 12.5px; color: var(--mut); margin-top: 4px; }
.verdict.hot { color: #FF9EA2; }
.mi { font-weight: 400; color: var(--mut); font-size: 11.5px; margin-left: auto; font-variant-numeric: tabular-nums; }
.srow { display: grid; grid-template-columns: 112px 1fr 150px; gap: 8px; align-items: center; margin: 7px 0; font-size: 12px; }
.sname { font-weight: 600; }
.strip { position: relative; height: 16px; background: #15213A; border-radius: 4px; }
.whisk, .box { position: absolute; top: 4px; height: 8px; border-radius: 3px; }
.box { top: 2px; height: 12px; opacity: .9; }
.med { position: absolute; top: 1px; width: 2px; height: 14px; background: #0B1320; }
.you { position: absolute; top: -4px; width: 3px; height: 24px; background: #FFFFFF; box-shadow: 0 0 8px #fff; border-radius: 2px; transform: translateX(-1px); }
.spct { color: var(--mut); font-variant-numeric: tabular-nums; }
.flag { margin-top: 8px; font-size: 12px; border-radius: 8px; padding: 6px 10px; }
.flag.bad { background: #3A1A1D; color: #FFB3B7; border: 1px solid #6B2A30; }
.flag.ok { background: #13283A; color: #A9C8E8; border: 1px solid #22415F; }
.lab-title { font-weight: 650; color: var(--ink); font-size: 14px; }
.lab-sub { color: var(--mut); font-size: 12px; margin-top: -4px; }
footer { display: none !important; }
"""

HERO = """<div id="hero"><h1>OculoGuard · <span>Clinic Shift Lab</span></h1>
<p>A diabetic-retinopathy model trained on one hospital (APTOS, India) loses a lot of accuracy at other clinics.
Pick a real test photo from three hospitals, then <b>move it to another camera</b> with the sliders and watch five
independently trained models agree, disagree, or confidently go wrong.</p></div>"""
WARN = ("<div id='warn'><b>Research prototype, not a medical device.</b> Not for diagnosis, screening or triage. "
        "Measured on public data only; see the README for how much performance drops on other datasets.</div>")


def build_ui(ens: Ensemble, gallery_items):
    state = {"crop": None, "origin": None, "grade": None}

    def analyse(warmth, exposure, blur, resolution, noise, fov):
        if state["crop"] is None:
            return None, None, None, "<div class='card'><div class='sub'>Pick an image from the gallery or upload one.</div></div>"
        shifted = simulate(state["crop"], warmth, exposure, blur, resolution, noise, fov)
        members, cam, seen = ens(shifted)
        small = cv2.resize(shifted, cam.shape[::-1], interpolation=cv2.INTER_AREA)
        return shifted, seen, overlay(small, cam), readout_html(members, ens.threshold, ens.ref, state["origin"], state["grade"])

    def pick(evt: gr.SelectData, *sl):
        img, _, key, grade = gallery_items[evt.index]
        state.update(crop=img, origin=key, grade=grade)
        return analyse(*sl)

    def upload(img, *sl):
        if img is None:
            return analyse(*sl)
        state.update(crop=circular_crop(img[..., :3].astype(np.uint8), 256), origin=None, grade=None)
        return analyse(*sl)

    with gr.Blocks(title="OculoGuard · Clinic Shift Lab") as ui:
        gr.HTML(HERO)
        gr.HTML(WARN)
        with gr.Row(equal_height=False):
            with gr.Column(scale=4, elem_classes="panel"):
                gr.HTML("<div class='lab-title'>1 · Choose a photo</div><div class='lab-sub'>real test images, never seen in training</div>")
                gal = gr.Gallery([(g[0], g[1]) for g in gallery_items], columns=4, height=250, allow_preview=False,
                                 show_label=False, object_fit="cover")
                up = gr.Image(type="numpy", label="…or upload a fundus photo", height=170, sources=["upload"])
                gr.HTML("<div class='lab-title' style='margin-top:6px'>2 · Move it to another clinic</div><div class='lab-sub'>a fictional camera; all at neutral = original photo</div>")
                warmth = gr.Slider(-1, 1, 0, step=0.05, label="Colour cast  (cool ← → warm)")
                exposure = gr.Slider(-1.5, 1.5, 0, step=0.05, label="Exposure (stops)")
                blur = gr.Slider(0, 4, 0, step=0.1, label="Defocus blur (σ, px)")
                resolution = gr.Slider(0.15, 1.0, 1.0, step=0.05, label="Sensor resolution (fraction)")
                noise = gr.Slider(0, 0.12, 0, step=0.005, label="Sensor noise")
                fov = gr.Slider(0, 0.2, 0, step=0.01, label="Field of view cut top/bottom (fraction)")
                reset = gr.Button("Reset camera", size="sm")
            with gr.Column(scale=4, elem_classes="panel"):
                gr.HTML("<div class='lab-title'>3 · What goes in</div>")
                with gr.Row():
                    shown = gr.Image(label="photo after the simulated camera", height=260, interactive=False)
                    seen = gr.Image(label="what the network sees (Ben Graham)", height=260, interactive=False)
                cam = gr.Image(label="Grad-CAM: where the evidence for the predicted grade is", height=300, interactive=False)
            with gr.Column(scale=5):
                out = gr.HTML("<div class='card'><div class='sub'>Pick an image from the gallery or upload one.</div></div>")
        sliders = [warmth, exposure, blur, resolution, noise, fov]
        outs = [shown, seen, cam, out]
        gal.select(pick, inputs=sliders, outputs=outs)
        up.upload(upload, inputs=[up] + sliders, outputs=outs)
        for s in sliders:
            s.release(analyse, inputs=sliders, outputs=outs)
        reset.click(lambda: (0, 0, 0, 1.0, 0, 0), outputs=sliders).then(analyse, inputs=sliders, outputs=outs)
        def start(*sl):  # open on an IDRiD DR image so the page is never empty
            if gallery_items:
                img, _, key, grade = gallery_items[min(5, len(gallery_items) - 1)]
                state.update(crop=img, origin=key, grade=grade)
            return analyse(*sl)
        ui.load(start, inputs=sliders, outputs=outs)
    return ui


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="baseline_r50")
    ap.add_argument("--device", default="cpu", help="cpu (default, never competes with training) or cuda")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="public Gradio link: off by default, do not use with patient data")
    ap.add_argument("--runs-dir", default=None, help="trained runs folder (default: <repo>/runs)")
    ap.add_argument("--data-dir", default=None, help="data folder for the gallery (default: <repo>/data)")
    a = ap.parse_args()
    if a.runs_dir:
        RUNS = Path(a.runs_dir)
    if a.data_dir:
        DATA = Path(a.data_dir)
    if a.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    ens = Ensemble(a.exp, a.device)
    ui = build_ui(ens, load_gallery())
    ui.launch(share=a.share, server_name="127.0.0.1", server_port=a.port, css=CSS,
              theme=gr.themes.Base(primary_hue="amber", neutral_hue="slate").set(
                  body_background_fill="#0B1320", block_background_fill="#111C2E", block_border_color="#1F2E48",
                  block_label_text_color="#8C9AB3", body_text_color="#E9EEF6", input_background_fill="#0E1828",
                  slider_color="#E8A33D", button_secondary_background_fill="#1A273D", button_secondary_text_color="#E9EEF6"))
