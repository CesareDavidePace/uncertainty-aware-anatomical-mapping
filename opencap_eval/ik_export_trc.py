"""Write per-trial TRC files (60 Hz, mm, 43 *_study markers) from a run_inference.py npz,
for OpenSim IK with the released setup (opencap_eval/ik_run.py).

Sources: en (ensemble mean), mc (MC-dropout mean), hyb_en / hyb_mc (same, placed at the augmenter mid-ASIS), aug60 (released augmenter, resampled to
60 Hz like the model inputs: TRC-writer check). Absolute positions: model = prediction +
video midHip (a per-frame rigid shift, absorbed by the pelvis translation in IK);
augmenter = its own centred markers + its own mid-ASIS.
Usage: python opencap_eval/ik_export_trc.py NPZ OUT_ROOT --sources en mc aug60
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from opencap_eval.common import AUGMENTER_NAMES, DATA_ROOT_DEFAULT  # noqa: E402
from opencap_eval.run_inference import FPS, load_trial  # noqa: E402


def write_trc(path, t, X, names):
    """X: (T, M, 3) in mm."""
    T, M, _ = X.shape
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(f"PathFileType\t4\t(X/Y/Z)\t{os.path.basename(path)}\n")
        f.write("DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\tOrigDataStartFrame\tOrigNumFrames\n")
        f.write(f"{FPS:g}\t{FPS:g}\t{T}\t{M}\tmm\t{FPS:g}\t1\t{T}\n")
        f.write("Frame#\tTime\t" + "\t\t\t".join(names) + "\t\t\n")
        f.write("\t\t" + "\t".join(f"X{i + 1}\tY{i + 1}\tZ{i + 1}" for i in range(M)) + "\n\n")
        for k in range(T):
            f.write(f"{k + 1}\t{t[k]:.6f}\t" + "\t".join(f"{v:.5f}" for v in X[k].reshape(-1)) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("out_root")
    ap.add_argument("--sources", nargs="+", default=["en", "mc", "aug60"])
    ap.add_argument("--det", default="HRNet")
    ap.add_argument("--cams", default="2-cameras")
    a = ap.parse_args()
    z = np.load(a.npz)
    subj, trial, frame = z["subject"], z["trial"], z["frame"]
    n = 0
    for s, tr in sorted(set(zip(subj, trial))):
        sel = np.flatnonzero((subj == s) & (trial == tr))
        sel = sel[np.argsort(frame[sel])]
        fr = frame[sel]
        assert (np.diff(fr) == 1).all(), (s, tr)  # contiguous frames
        d = load_trial(os.path.join(DATA_ROOT_DEFAULT, s, "MarkerData", "Video", a.det, a.cams, f"{tr}_videoAndMocap.trc"))
        t = d["t"][fr]
        for src in a.sources:
            if src == "aug60":
                X = d["aug_c"][fr] + d["aug_root"][fr][:, None]
            elif src.startswith("hyb_"):  # hybrid: model landmarks placed at the augmenter's mid-ASIS
                X = z[f"mu_{src[4:]}"][sel] + d["aug_root"][fr][:, None]
            else:
                X = z[f"mu_{src}"][sel] + d["kp_root"][fr][:, None]
            write_trc(os.path.join(a.out_root, src, s, f"{tr}.trc"), t, X * 1000, AUGMENTER_NAMES)
        n += 1
    print(f"wrote {n} trials x {a.sources}")


if __name__ == "__main__":
    main()
