"""Course TIGER four-class semantic segmentation."""
import os
from pathlib import Path

_cache = Path(__file__).resolve().parents[1] / ".cache"
os.environ.setdefault("HF_HOME", str(_cache / "huggingface"))
os.environ.setdefault("TORCH_HOME", str(_cache / "torch"))
os.environ.setdefault("MPLCONFIGDIR", str(_cache / "matplotlib"))
