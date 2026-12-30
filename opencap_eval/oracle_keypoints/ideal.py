"""Ideal keypoints and virtual markers for LabValidation: same local positions as the training corpus (keypoint_definition.json; targets from
LaiUhlrich2022_markers_augmenter.xml), scaled with the subject's mocap model and moved by the released mocap IK (cache/poses)."""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "../.."))
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from check_definition import markers  # noqa: E402
from opencap_eval.common import AUGMENTER_NAMES, DATA_ROOT_DEFAULT, INPUT_KEYPOINTS, LOWER_EXACT_IDX, OUTPUT_NAMES, activity_of  # noqa: E402,F401
from opencap_eval.reconcile_augmenter import align  # noqa: E402
from opencap_eval.run_inference import build_windows  # noqa: E402

OUT = os.path.join(ROOT, "outputs/oracle_keypoints"); FPS, MAX_LAG = 60.0, 18
_d = json.load(open(os.path.join(OUT, "keypoint_definition.json")))["keypoints"]
_a = markers("LaiUhlrich2022_markers_augmenter.xml")
KP_DEF = [(_d[n]["body"], np.array(_d[n]["location"])) for n in INPUT_KEYPOINTS]
MK_DEF = [_a[n.replace("_study", "")] for n in AUGMENTER_NAMES]


class Subject:
    def __init__(self, s, tag=""):
        self.z = np.load(os.path.join(OUT, "cache/poses", s + ".npz")); self.b = list(self.z["bodies"]); self.scale = self.z["scale"]
        self.z60 = np.load(os.path.join(OUT, "cache/poses60" + tag, s + ".npz")); self.pelvis_z = None   # pelvis_z: alternative width of the pelvis (control 1)

    def local(self, defs):
        i = [self.b.index(b) for b, _ in defs]; sc = self.scale.copy()
        if self.pelvis_z: sc[self.b.index("pelvis"), 2] = self.pelvis_z
        return i, np.stack([l * sc[k] for k, (_, l) in zip(i, defs)])

    def points60(self, trial, defs, times):
        """world positions (m) on the 60 Hz grid, from interpolated joint coordinates + forward kinematics (body_poses60.py); NaN outside the IK"""
        i, p = self.local(defs); k, ok = self.index60(trial, times); o = np.full((len(times), len(defs), 3), np.nan)
        R, t = self.z60[trial + "/R"][k[ok]], self.z60[trial + "/t"][k[ok]]
        o[ok] = np.einsum("tnij,nj->tni", R[:, i], p) + t[:, i]
        return o

    def index60(self, trial, times):
        g = self.z60[trial + "/time"]; k = np.rint((times - g[0]) * FPS).astype(int); ok = (k >= 0) & (k < len(g))
        assert np.abs(g[k[ok]] - times[ok]).max() < 1e-6
        return k, ok

    def points(self, trial, defs, times):
        """world positions (T, n, 3) in m at the given times: computed at 100 Hz, then linear interpolation as in common.resample; NaN outside the IK"""
        R, t, tm = (self.z[f"{trial}/{k}"] for k in ("R", "t", "time"))
        i = [self.b.index(b) for b, _ in defs]; p = np.stack([l * self.scale[k] for k, (_, l) in zip(i, defs)])
        W = np.einsum("tnij,nj->tni", R[:, i], p) + t[:, i]
        return interp(tm, W, times)


def interp(tm, W, times):
    F = W.reshape(len(W), -1); o = np.stack([np.interp(times, tm, F[:, j]) for j in range(F.shape[1])], 1)
    o[(times < tm[0] - 1e-6) | (times > tm[-1] + 1e-6)] = np.nan
    return o.reshape(len(times), *W.shape[1:])


def load(det="HRNet"):
    """{(subject, trial): dict(video trial + ideal keypoints and virtual markers at t + lag)}"""
    _, _, per = build_windows(DATA_ROOT_DEFAULT, det, "2-cameras")
    S = {s: Subject(s, "" if det == "HRNet" else "_OP") for s in sorted({k[0] for k in per})}
    for (s, t), d in per.items():
        ideal0 = S[s].points60(t, KP_DEF, d["t"]); ok = np.isfinite(ideal0).all((1, 2)) & np.isfinite(d["kp"]).all((1, 2))
        a, b = np.flatnonzero(ok)[[0, -1]]; assert ok[a:b + 1].all()
        _, _, lag, _ = align(ideal0[a:b + 1] * 1000, d["kp"][a:b + 1] * 1000, max_lag=MAX_LAG)
        tt = d["t"] + lag / FPS
        d.update(lag=int(lag), kp_ideal0=ideal0, kp_ideal=S[s].points60(t, KP_DEF, tt), virt=S[s].points60(t, MK_DEF, tt), virt0=S[s].points60(t, MK_DEF, d["t"]), subj=S[s])
    return per
