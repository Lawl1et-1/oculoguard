"""SimCLR pretraining.   python scripts/run_ssl.py configs/simclr_pretrain_r50.yaml [--set ssl_epochs=1]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from oculoguard.ssl import pretrain  # noqa: E402
from oculoguard.utils import load_config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("--set", nargs="*", default=[])
a = ap.parse_args()
print(pretrain(load_config(a.config, a.set)))
