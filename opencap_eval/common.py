"""Shared definitions for the OpenCap LabValidation evaluation.

All conventions here mirror the AMASS training pipeline
(lib/data/amass/amass_data_module.py):
  * coordinates in metres, y-up;
  * input keypoints centred on midHip (input index 5), per frame;
  * landmarks centred on the mid-point of RASIS/LASIS (output indices 0/1), per frame;
  * no scaling / no standardisation (no statistics were saved in training);
  * 60-frame windows at 60 Hz.
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lib.paths import LABVALIDATION_DIR as DATA_ROOT_DEFAULT  # noqa: E402  (override with $LABVALIDATION_DIR)

# ---------------------------------------------------------------------------
# Model input: 20 keypoints, order documented in amass_data_module.py
# OpenCap video keypoints carry exactly these names (pre-augmenter).
# ---------------------------------------------------------------------------
INPUT_KEYPOINTS = [
    "Neck", "RShoulder", "LShoulder", "RHip", "LHip", "midHip",
    "RKnee", "LKnee", "RAnkle", "LAnkle", "RHeel", "LHeel",
    "RSmallToe", "LSmallToe", "RBigToe", "LBigToe",
    "RElbow", "LElbow", "RWrist", "LWrist",
]
ROOT_INPUT_IDX = 5  # midHip

# ---------------------------------------------------------------------------
# Model output: 43 landmarks, in the OpenCap marker-enhancer "all markers"
# order (lib/data/amass/split_anatomical_landmarks.py and
# jointwise_uncertainty_eval.py): 0-20 body, 21-28 arms, 29-34 thigh
# clusters, 35-40 shank clusters, 41-42 HJC. Verified empirically on OpenCap
# by optimal assignment of model outputs to augmenter markers (all 43 matched
# on the diagonal). NOTE: lib/model/loss.py:AMASS_NAME2IDX uses a different
# order (HJC = 33/34) and is not used here.
# ---------------------------------------------------------------------------
OUTPUT_LANDMARKS = [
    ("RASIS", "r.ASIS_study"), ("LASIS", "L.ASIS_study"),
    ("RPSIS", "r.PSIS_study"), ("LPSIS", "L.PSIS_study"),
    ("RKnee", "r_knee_study"), ("RMKnee", "r_mknee_study"),
    ("RAnkle", "r_ankle_study"), ("RMAnkle", "r_mankle_study"),
    ("RToe", "r_toe_study"), ("R5meta", "r_5meta_study"), ("RCalc", "r_calc_study"),
    ("LKnee", "L_knee_study"), ("LMKnee", "L_mknee_study"),
    ("LAnkle", "L_ankle_study"), ("LMAnkle", "L_mankle_study"),
    ("LToe", "L_toe_study"), ("LCalc", "L_calc_study"), ("L5meta", "L_5meta_study"),
    ("RShoulder", "r_shoulder_study"), ("LShoulder", "L_shoulder_study"), ("C7", "C7_study"),
    ("RElbowLat", "r_lelbow_study"), ("RElbowMed", "r_melbow_study"),
    ("RWristLat", "r_lwrist_study"), ("RWristMed", "r_mwrist_study"),
    ("LElbowLat", "L_lelbow_study"), ("LElbowMed", "L_melbow_study"),
    ("LWristLat", "L_lwrist_study"), ("LWristMed", "L_mwrist_study"),
    ("RThigh1", "r_thigh1_study"), ("RThigh2", "r_thigh2_study"), ("RThigh3", "r_thigh3_study"),
    ("LThigh1", "L_thigh1_study"), ("LThigh2", "L_thigh2_study"), ("LThigh3", "L_thigh3_study"),
    ("RSh1", "r_sh1_study"), ("RSh2", "r_sh2_study"), ("RSh3", "r_sh3_study"),
    ("LSh1", "L_sh1_study"), ("LSh2", "L_sh2_study"), ("LSh3", "L_sh3_study"),
    ("RHJC", "RHJC_study"), ("LHJC", "LHJC_study"),
]
OUTPUT_NAMES = [a for a, _ in OUTPUT_LANDMARKS]
AUGMENTER_NAMES = [b for _, b in OUTPUT_LANDMARKS]

# ---------------------------------------------------------------------------
# Ground truth: lab mocap marker for each model output.
# status: "exact" (same bony landmark in the OpenCap marker protocol),
#         "approx" (derived quantity: HJC), "absent" (no marker in dynamic
#         trials, or technical cluster markers without anatomical definition).
# Only "exact" landmarks enter the primary error.
# ---------------------------------------------------------------------------
GT_MAP = {
    "RASIS": ("r.ASIS", "exact"), "LASIS": ("L.ASIS", "exact"),
    "RPSIS": ("r.PSIS", "exact"), "LPSIS": ("L.PSIS", "exact"),
    "RKnee": ("r_knee", "exact"), "LKnee": ("L_knee", "exact"),
    "RAnkle": ("r_ankle", "exact"), "LAnkle": ("L_ankle", "exact"),
    "RToe": ("r_toe", "exact"), "LToe": ("L_toe", "exact"),
    "R5meta": ("r_5meta", "exact"), "L5meta": ("L_5meta", "exact"),
    "RCalc": ("r_calc", "exact"), "LCalc": ("L_calc", "exact"),
    "RShoulder": ("R_Shoulder", "exact"), "LShoulder": ("L_Shoulder", "exact"),
    "C7": ("C7", "exact"),
    "RElbowLat": ("R_elbow_lat", "exact"), "RElbowMed": ("R_elbow_med", "exact"),
    "RWristLat": ("R_wrist_radius", "exact"), "RWristMed": ("R_wrist_ulna", "exact"),
    "LElbowLat": ("L_elbow_lat", "exact"), "LElbowMed": ("L_elbow_med", "exact"),
    "LWristLat": ("L_wrist_radius", "exact"), "LWristMed": ("L_wrist_ulna", "exact"),
    "RHJC": ("R_HJC", "approx"), "LHJC": ("L_HJC", "approx"),
    # medial knee/ankle exist only in static trials -> absent in dynamic trials
    "RMKnee": (None, "absent"), "LMKnee": (None, "absent"),
    "RMAnkle": (None, "absent"), "LMAnkle": (None, "absent"),
    # cluster (technical) markers: no defensible anatomical correspondence
    **{n: (None, "absent") for n in [
        "RThigh1", "RThigh2", "RThigh3", "LThigh1", "LThigh2", "LThigh3",
        "RSh1", "RSh2", "RSh3", "LSh1", "LSh2", "LSh3"]},
}
EXACT_IDX = [i for i, n in enumerate(OUTPUT_NAMES) if GT_MAP[n][1] == "exact"]
APPROX_IDX = [i for i, n in enumerate(OUTPUT_NAMES) if GT_MAP[n][1] == "approx"]
ARM_EXACT_IDX = [i for i in EXACT_IDX if 21 <= i <= 28]
LOWER_EXACT_IDX = [i for i in EXACT_IDX if i not in ARM_EXACT_IDX]

ACTIVITY_PATTERNS = [
    ("walkingTS", r"^walkingTS\d+$"), ("walking", r"^walking\d+$"),
    ("squatsAsym", r"^squatsAsym\d+$"), ("squats", r"^squats\d+$"),
    ("STSweakLegs", r"^STSweakLegs\d+$"), ("STS", r"^STS\d+$"),
    ("DJAsym", r"^DJAsym\d+$"), ("DJ", r"^DJ\d+$"), ("static", r"^static\d+$"),
]

POSE_DETECTORS = ["OpenPose_default", "OpenPose_highAccuracy", "HRNet"]
CAMERA_SETUPS = ["2-cameras", "3-cameras", "5-cameras"]


def activity_of(trial: str) -> str:
    for name, pat in ACTIVITY_PATTERNS:
        if re.match(pat, trial):
            return name
    return "unknown"


@dataclass
class Trc:
    names: list
    time: np.ndarray
    xyz: np.ndarray  # (T, M, 3) in file units
    rate: float
    units: str

    def get(self, name: str) -> np.ndarray:
        return self.xyz[:, self.names.index(name)]


def read_trc(path: str) -> Trc:
    with open(path, "r") as f:
        lines = f.read().splitlines()
    keys = lines[1].split("\t")
    vals = lines[2].split("\t")
    meta = dict(zip(keys, vals))
    names = [n for n in lines[3].split("\t")[2:] if n.strip() != ""]
    rows = []
    for line in lines[5:]:
        parts = line.split("\t")
        if len(parts) < 3 or parts[0].strip() == "":
            continue
        rows.append([float(p) if p.strip() not in ("", "nan", "NaN") else np.nan for p in parts])
    width = 2 + 3 * len(names)
    arr = np.full((len(rows), width), np.nan)
    for i, r in enumerate(rows):
        arr[i, : min(width, len(r))] = r[:width]
    return Trc(
        names=names,
        time=arr[:, 1],
        xyz=arr[:, 2:].reshape(len(rows), len(names), 3),
        rate=float(meta["DataRate"]),
        units=meta["Units"].strip(),
    )


def resample(time: np.ndarray, x: np.ndarray, rate_out: float = 60.0):
    """Linear interpolation of (T, M, 3) onto a uniform grid at rate_out.

    NaNs propagate: an output sample is NaN if either bracketing input sample
    is NaN (no gap filling).
    """
    t0, t1 = float(time[0]), float(time[-1])
    n_out = int(np.floor((t1 - t0) * rate_out + 1e-9)) + 1
    t_new = t0 + np.arange(n_out) / rate_out
    flat = x.reshape(len(time), -1)
    out = np.empty((n_out, flat.shape[1]))
    for j in range(flat.shape[1]):
        out[:, j] = np.interp(t_new, time, flat[:, j])  # NaN-propagating
    # np.interp does not propagate NaN reliably; enforce it explicitly
    nan_mask = np.isnan(flat).astype(float)
    nan_new = np.empty_like(out)
    for j in range(flat.shape[1]):
        nan_new[:, j] = np.interp(t_new, time, nan_mask[:, j])
    out[nan_new > 0] = np.nan
    return t_new, out.reshape(n_out, *x.shape[1:])


def window_starts(n_frames: int, win: int = 60, mode: str = "cover"):
    """Window start indices.

    mode="stride": non-overlapping windows, tail dropped (AMASS protocol).
    mode="cover":  non-overlapping windows plus one end-anchored window so
                   that every frame is scored exactly once with a full
                   60-frame context. Returns (start, first_scored_offset).
    """
    if n_frames < win:
        return []
    starts = [(s, 0) for s in range(0, n_frames - win + 1, win)]
    if mode == "cover":
        covered = starts[-1][0] + win
        if covered < n_frames:
            s = n_frames - win
            starts.append((s, covered - s))
    return starts


def list_trials(root: str):
    out = []
    for subj in sorted(os.listdir(root), key=lambda s: (len(s), s)):
        mdir = os.path.join(root, subj, "MarkerData", "Mocap")
        if not subj.startswith("subject") or not os.path.isdir(mdir):
            continue
        for f in sorted(os.listdir(mdir)):
            if f.endswith(".trc"):
                out.append((subj, f[:-4]))
    return out
