"""Prepare frozen Train mining dependencies only when an experiment requests them."""
import subprocess
import sys

from .common import PROJECT, project_path
from .refinement_sampling import load_hard_negatives


def ensure_sampling_dependency(config):
    if not config.get("hard_negative_manifest"):
        return
    path = project_path(config["hard_negative_manifest"])
    if not path.exists():
        checkpoint = project_path(config["hard_negative_checkpoint"])
        if not checkpoint.exists():
            raise FileNotFoundError(f"Train the mining source first: {checkpoint}")
        subprocess.run([sys.executable, "-u", "-m", "tigerseg.mine_hard_negatives",
                        "--checkpoint", str(checkpoint), "--output", str(path)], cwd=PROJECT, check=True)
    load_hard_negatives(config)  # Refuse stale data/checkpoint/IDs; never silently regenerate.
