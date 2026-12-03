"""OculoGuard: domain generalization and uncertainty for retinal fundus DR grading.

Research code only. Not a medical device; not for diagnosis.
"""
import os as _os
from pathlib import Path as _Path

# keep pretrained-weight caches inside the project (avoids filling the system drive)
_CACHE = _Path(__file__).resolve().parents[2] / ".cache"
_os.environ.setdefault("HF_HOME", str(_CACHE / "huggingface"))
_os.environ.setdefault("TORCH_HOME", str(_CACHE / "torch"))

__version__ = "0.1.0"
