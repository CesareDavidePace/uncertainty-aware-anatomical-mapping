"""Default locations of data and checkpoints.

Every location can be overridden with an environment variable; the defaults assume the layout
described in the README (everything under ``data/`` and ``checkpoints/`` in the repository root).

  ENHANCER_DATA_DIR    marker-enhancer training data (folder with h5_dataset*_60_openpose/)
  ENHANCER_SPLIT_FILE  subject split of the marker enhancer (subjectSplit_curated.npy)
  LABVALIDATION_DIR    OpenCap LabValidation dataset (LabValidation_withoutVideos/)
  UAM_CKPT_DIR         trained models (lstm_s43.ckpt ... lstm_s57.ckpt)
"""
from __future__ import annotations

import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO, "data")

ENHANCER_DATA_DIR = os.environ.get("ENHANCER_DATA_DIR", os.path.join(DATA_DIR, "training_data_curated_60_openpose"))
ENHANCER_SPLIT_FILE = os.environ.get("ENHANCER_SPLIT_FILE")
LABVALIDATION_DIR = os.environ.get("LABVALIDATION_DIR", os.path.join(DATA_DIR, "LabValidation_withoutVideos"))
CKPT_DIR = os.environ.get("UAM_CKPT_DIR", os.path.join(REPO, "checkpoints"))

# Default networks: series A, seeds 43-47 (the deep ensemble); MC dropout uses the same five networks,
# one at a time (MC_SEED is the default of the single-network functions). Series B is 48-52, series C 53-57.
MC_SEEDS = (43, 44, 45, 46, 47)
MC_SEED = 43
ENSEMBLE_SEEDS = (43, 44, 45, 46, 47)


def ckpt(seed: int) -> str:
    """Path of the trained LSTM with the given seed."""
    return os.path.join(CKPT_DIR, f"lstm_s{seed}.ckpt")


def split_file(root_dir: str | None = None) -> str:
    """Subject split file: $ENHANCER_SPLIT_FILE, else next to or one level above the data folder."""
    if ENHANCER_SPLIT_FILE:
        return ENHANCER_SPLIT_FILE
    root_dir = root_dir or ENHANCER_DATA_DIR
    for c in (os.path.join(root_dir, "subjectSplit_curated.npy"),
              os.path.join(os.path.dirname(os.path.normpath(root_dir)), "subjectSplit_curated.npy"),
              os.path.join(DATA_DIR, "subjectSplit_curated.npy")):
        if os.path.exists(c):
            return c
    return os.path.join(DATA_DIR, "subjectSplit_curated.npy")
