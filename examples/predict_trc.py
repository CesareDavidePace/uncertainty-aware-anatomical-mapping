"""Run the trained models on one OpenCap TRC file: landmarks, per-frame uncertainty and flags.

Input: a TRC file with the 20 OpenCap video keypoints (Neck, RShoulder, ..., LWrist; mm or m,
y-up), for example <subject>/MarkerData/Video/HRNet/2-cameras/<trial>_videoAndMocap.trc of
OpenCap LabValidation or the pre-augmenter TRC written by OpenCap.
Output (in --out-dir):
  <name>_landmarks.npz  mu (T, 43, 3) landmarks in metres, centred on the mid-point of the two
                        ASIS (as predicted by the model); var (T, 43, 3); names; time
  <name>_frames.csv     time, frame uncertainty u_t (mean variance over the 17 lower-body and
                        trunk landmarks, mm^2), its percentile within the trial, and keep (1/0):
                        the --coverage fraction of frames with the lowest u_t is kept
Usage:
  python examples/predict_trc.py TRIAL.trc --estimator ensemble --coverage 0.75 --out-dir out/
The deep ensemble (seeds 43-47) is the recommended estimator on video; --estimator mc uses
MC dropout (seed 42, 50 passes).
"""
import argparse
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from opencap_eval.common import INPUT_KEYPOINTS, LOWER_EXACT_IDX, OUTPUT_NAMES, ROOT_INPUT_IDX, read_trc, resample, window_starts  # noqa: E402
from opencap_eval.run_inference import ENSEMBLE_CKPTS, FPS, MC_CKPT, WIN, load_model, predict_ensemble, predict_mc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trc")
    ap.add_argument("--estimator", choices=["ensemble", "mc"], default="ensemble")
    ap.add_argument("--coverage", type=float, default=0.75, help="fraction of frames to keep")
    ap.add_argument("--out-dir", default=".")
    a = ap.parse_args()

    v = read_trc(a.trc)
    scale = 1e-3 if v.units.lower() == "mm" else 1.0
    kp = np.stack([v.get(n) for n in INPUT_KEYPOINTS], 1) * scale
    t, kp = resample(v.time, kp, FPS)
    kp_c = (kp - kp[:, ROOT_INPUT_IDX:ROOT_INPUT_IDX + 1]).astype(np.float32)
    ws = window_starts(len(t), WIN, "cover")
    if not ws:
        sys.exit(f"the trial must have at least {WIN} frames at {FPS:.0f} Hz")
    X = np.stack([kp_c[s:s + WIN] for s, _ in ws])

    dev = torch.device("cpu")
    if a.estimator == "ensemble":
        mu_w, var_w = predict_ensemble([load_model(c, dev) for c in ENSEMBLE_CKPTS], X, dev)
    else:
        mu_w, var_w = predict_mc(load_model(MC_CKPT, dev), X, dev)
    mu = np.full((len(t), len(OUTPUT_NAMES), 3), np.nan, np.float32)
    var = np.full_like(mu, np.nan)
    for k, (s, off) in enumerate(ws):  # every frame is scored once, with a full 60-frame context
        mu[s + off:s + WIN], var[s + off:s + WIN] = mu_w[k, off:], var_w[k, off:]

    u = var[:, LOWER_EXACT_IDX].mean(axis=(1, 2)) * 1e6  # mm^2
    pct = (np.argsort(np.argsort(u)) + 0.5) / len(u)
    keep = (pct <= a.coverage).astype(int)

    os.makedirs(a.out_dir, exist_ok=True)
    name = os.path.splitext(os.path.basename(a.trc))[0]
    np.savez_compressed(os.path.join(a.out_dir, f"{name}_landmarks.npz"), mu=mu, var=var, time=t,
                        names=np.array(OUTPUT_NAMES), estimator=a.estimator)
    np.savetxt(os.path.join(a.out_dir, f"{name}_frames.csv"), np.c_[t, u, pct, keep], delimiter=",",
               header="time_s,u_t_mm2,percentile_in_trial,keep", comments="", fmt=["%.4f", "%.3f", "%.4f", "%d"])
    print(f"{name}: {len(t)} frames, {keep.sum()} kept ({a.coverage:.0%}); median u_t {np.median(u):.1f} mm^2 "
          f"-> {a.out_dir}/{name}_landmarks.npz, {name}_frames.csv")


if __name__ == "__main__":
    main()
