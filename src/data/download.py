"""Dataset download helpers for POP909 (and optional EMOPIA) on Colab/Kaggle/local."""

from __future__ import annotations

import subprocess
from pathlib import Path

POP909_REPO = "https://github.com/music-x-lab/POP909-Dataset.git"


def download_pop909(target_dir: str | Path) -> Path:
    """Clone the official POP909 dataset repository if not already present."""
    target = Path(target_dir)
    pop_dir = target / "POP909-Dataset"
    if pop_dir.exists() and any(pop_dir.iterdir()):
        return pop_dir

    target.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", POP909_REPO, str(pop_dir)],
        check=True,
    )
    return pop_dir
