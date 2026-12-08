"""OculoGuard Gradio demo: fundus image -> DR grade probabilities + uncertainty + Grad-CAM.

    python app/demo.py --exp baseline_r50 [--share]

RESEARCH PROTOTYPE. NOT A MEDICAL DEVICE. NOT FOR DIAGNOSIS OR SCREENING.

If several seeds of the experiment exist, they are used as a deep ensemble (uncertainty =
mutual information across members); otherwise MC-dropout on the single model.
The "high uncertainty" flag uses the 80th percentile of the same score on the source
validation set (i.e. ~20% of in-domain validation images would also be flagged).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Gradio writes every upload to a temp folder (default: the system temp dir). Keep it in the
# project so uploads still work when the system drive is full (issue #3). Must be set before
# gradio is imported.
os.environ.setdefault("GRADIO_TEMP_DIR", str(ROOT / ".cache" / "gradio"))
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
sys.path.insert(0, str(ROOT / "src"))
from oculoguard import gpu_ops  # noqa: E402
from oculoguard import metrics as M  # noqa: E402
from oculoguard.data import GRADE_NAMES  # noqa: E402
from oculoguard.gradcam import gradcam, overlay  # noqa: E402
from oculoguard.models import predict_logits  # noqa: E402
from oculoguard.predict import load_model  # noqa: E402
from oculoguard.preprocess import circular_crop, clahe  # noqa: E402
from oculoguard.utils import device  # noqa: E402

DISCLAIMER = ("**Research prototype, not a medical device.** Outputs are not a diagnosis and must not be used "
              "for clinical decisions. The model was trained on one public dataset (APTOS 2019) and its accuracy "
              "drops on images from other cameras/clinics; see the README for measured limitations.")


class Predictor:
    def __init__(self, exp: str, mc_samples: int = 20):
        self.dev = device()
        runs = sorted((ROOT / "runs" / exp).glob("seed*/best.pt"))
        if not runs:
            raise SystemExit(f"no trained model under runs/{exp}/")
        self.cfgs = [json.loads((r.parent / "config.json").read_text(encoding="utf-8")) for r in runs]
        self.cfg = self.cfgs[0]
        self.models = [load_model(r.parent, c, self.dev) for r, c in zip(runs, self.cfgs)]
        self.mode = "ensemble" if len(self.models) > 1 else "mc_dropout"
        self.mc = mc_samples
        self.threshold = self._threshold(runs)

    def _threshold(self, runs):
        """80th percentile of the uncertainty score on source validation predictions."""
        vals = [np.load(r.parent / "preds" / "none" / f"{self.cfg['source']}_val.npz") for r in runs
                if (r.parent / "preds" / "none" / f"{self.cfg['source']}_val.npz").exists()]
        if not vals:
            return None
        if self.mode == "ensemble" and len(vals) == len(runs):
            members = np.stack([M.softmax(v["logits"]) for v in vals])
            u = M.uncertainty_scores(members.mean(0), members)["mutual_info"]
        elif "mc_logits" in vals[0].files:
            mc = M.softmax(vals[0]["mc_logits"].astype(np.float32))
            u = M.uncertainty_scores(mc.mean(0), mc)["mutual_info"]
        else:
            return None
        return float(np.quantile(u, 0.8))

    @torch.no_grad()
    def __call__(self, img_rgb: np.ndarray):
        if img_rgb is None:
            return None, None, "Upload a colour fundus photograph."
        crop = circular_crop(img_rgb[..., :3].astype(np.uint8), self.cfg["cache_size"])
        if self.cfg["cache_variant"] == "clahe":
            crop = clahe(crop)
        xb = torch.from_numpy(crop)[None].to(self.dev)
        x = gpu_ops.prepare_batch(xb, aug="none", norm=self.cfg["norm"], out_size=self.cfg["input_size"], g=None)
        x = x
        if self.mode == "ensemble":
            members = np.stack([predict_logits(m, x)[0].float().softmax(1).cpu().numpy() for m in self.models])
        else:
            _, mc = predict_logits(self.models[0], x, self.mc, self.cfg["drop_rate"])
            members = mc.float().softmax(-1).cpu().numpy()
        p = members.mean(0)                                  # (1, C)
        u = M.uncertainty_scores(p, members)
        cam, _ = gradcam(self.models[0], x, target=torch.tensor([int(p.argmax())], device=self.dev))
        cam = cam[0].float().cpu().numpy()
        small = np.asarray(torch.nn.functional.interpolate(
            torch.from_numpy(crop).permute(2, 0, 1)[None].float(), size=cam.shape, mode="area")[0].permute(1, 2, 0).byte())

        probs = {f"{i}: {n}": float(p[0, i]) for i, n in enumerate(GRADE_NAMES)}
        mi = float(u["mutual_info"][0])
        flag = ""
        if self.threshold is not None:
            flag = ("\n\n**High uncertainty**: above the 80th percentile of in-domain validation images. "
                    "Treat this output as unreliable." if mi > self.threshold else
                    "\n\nUncertainty is within the range seen on in-domain validation images "
                    "(this does not mean the prediction is correct).")
        text = (f"**Predicted grade:** {int(p.argmax())} ({GRADE_NAMES[int(p.argmax())]})  \n"
                f"**P(referable DR, grade ≥ 2):** {p[0, 2:].sum():.2f}  \n"
                f"**Predictive entropy:** {float(u['entropy'][0]):.3f}  \n"
                f"**Model disagreement (mutual information, {self.mode}):** {mi:.4f}"
                + (f" (flag threshold {self.threshold:.4f})" if self.threshold is not None else "") + flag
                + f"\n\nGrad-CAM shown for model seed {self.cfgs[0]['seed']}, predicted class.")
        return probs, overlay(small, cam), text


def build_ui(pred: Predictor):
    with gr.Blocks(title="OculoGuard (research demo)") as ui:
        gr.Markdown("# OculoGuard: DR grading with uncertainty (research demo)")
        gr.Markdown(DISCLAIMER)
        with gr.Row():
            inp = gr.Image(type="numpy", label="Fundus photograph")
            with gr.Column():
                lab = gr.Label(num_top_classes=5, label="Grade probabilities (ICDR 0-4)")
                txt = gr.Markdown()
            cam = gr.Image(label="Grad-CAM (predicted class)")
        gr.Button("Analyse", variant="primary").click(pred, inputs=inp, outputs=[lab, cam, txt])
    return ui


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="baseline_r50")
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    # local only by default: bind to the loopback interface, no public share link unless --share
    build_ui(Predictor(a.exp)).launch(share=a.share, server_name="127.0.0.1", server_port=a.port)
