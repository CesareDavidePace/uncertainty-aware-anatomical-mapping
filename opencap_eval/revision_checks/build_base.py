"""Frame-level base table of the revision checks (HRNet, 2 cameras, 47,822 frames). Read-only on existing outputs.
Every quantity is computed with the functions of opencap_eval/ (nothing is redefined); posture features and per-landmark
errors are new. Output: outputs/revision_checks/cache/base.npz (regenerable, not to be committed).
Usage: python opencap_eval/revision_checks/build_base.py
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, ROOT)
from opencap_eval.common import DATA_ROOT_DEFAULT, INPUT_KEYPOINTS, LOWER_EXACT_IDX as L, OUTPUT_NAMES  # noqa: E402
from opencap_eval.ik_model_analysis import ik_scores  # noqa: E402
from opencap_eval.joint_angles import IKD, at_times, read_mot  # noqa: E402
from opencap_eval.joint_angles_members import MEM  # noqa: E402
from opencap_eval.metrics import frame_error  # noqa: E402
from opencap_eval.qc_baselines import trial_scores  # noqa: E402
from opencap_eval.reconcile_augmenter import align  # noqa: E402
from opencap_eval.run_inference import FPS, load_trial  # noqa: E402
from opencap_eval.uhlrich_qc import L17, MAX_LAG, aligned_framewise  # noqa: E402

CFG, SEEDS = "HRNet__2-cameras", (42, 43, 44, 45, 46, 47)
IDX = [OUTPUT_NAMES.index(m) for m in L17]
CACHE = os.path.join(ROOT, "outputs/revision_checks/cache")
K = {n: i for i, n in enumerate(INPUT_KEYPOINTS)}


def posture(kp):
    """Posture from the 20 input keypoints (m, absolute, y up)."""
    def flex(s):
        a, b, c = (kp[:, K[s + j]] for j in ("Hip", "Knee", "Ankle"))
        v, w = a - b, c - b
        cos = (v * w).sum(-1) / (np.linalg.norm(v, axis=-1) * np.linalg.norm(w, axis=-1))
        return 180 - np.degrees(np.arccos(np.clip(cos, -1, 1)))
    return dict(knee_flexion=(flex("R") + flex("L")) / 2,
                pelvis_height=kp[:, K["midHip"], 1] - (kp[:, K["RAnkle"], 1] + kp[:, K["LAnkle"], 1]) / 2,
                kp_speed=np.linalg.norm(np.gradient(kp, 1 / FPS, axis=0), axis=-1).mean(1))


def per_landmark(gt, est):
    g, e, lag, _ = align(gt, est, max_lag=MAX_LAG)
    out = np.full(est.shape[:2], np.nan)
    s = max(0, -lag)
    out[s:s + len(e)] = np.linalg.norm(e - g, axis=-1)
    return out


def one(job):
    s, t, sel, fr, mus = job
    d = load_trial(os.path.join(DATA_ROOT_DEFAULT, s, "MarkerData", "Video", "HRNet", "2-cameras", f"{t}_videoAndMocap.trc"))
    tt, root = d["t"][fr], d["aug_root"][fr][:, None]
    gt = (d["gt_c"] + d["gt_root"][:, None])[fr][:, IDX] * 1000
    o, lag = {}, {}
    for k, mu in mus.items():
        o["eh_" + k], lag[k] = aligned_framewise(gt, (mu + root) * 1000)
    aug = (d["aug_c"][fr] + root)[:, IDX] * 1000
    _, lag["rel"] = aligned_framewise(gt, aug)
    o["lmU_en"], o["lmU_aug"] = per_landmark(gt, (mus["en"] + root) * 1000), per_landmark(gt, aug)
    o["lmR_en"] = np.linalg.norm(mus["en"] - d["gt_c"][fr][:, IDX], axis=-1) * 1000
    o["lmR_aug"] = np.linalg.norm(d["aug_c"][fr][:, IDX] - d["gt_c"][fr][:, IDX], axis=-1) * 1000
    for k, v in trial_scores("HRNet", "2-cameras", s, t).items():
        o["ea_uh" if k == "_aug_err_uhlrich" else "qc_" + k] = v[fr]
    for src in ("en", "mc", "hyb_en", "hyb_mc"):
        o["ik_" + src] = ik_scores(src, s, t, tt)["ik_rms"]
    ref = read_mot(os.path.join(DATA_ROOT_DEFAULT, s, "OpenSimData", "Mocap", "IK", f"{t}.mot"))
    rel = os.path.join(DATA_ROOT_DEFAULT, s, "OpenSimData", "Video", "HRNet", "2-cameras", "IK", f"{t}.mot")
    o["ref_h"], o["ref_r"] = (at_times(*ref, tt + lag[k] / FPS) for k in ("en", "rel"))
    o["ang_h"] = at_times(*read_mot(os.path.join(IKD, "hyb_en", s, f"{t}.mot")), tt)
    o["ang_r"] = at_times(*read_mot(rel), tt)
    o["VA"] = np.stack([at_times(*read_mot(os.path.join(IKD, m, s, f"{t}.mot")), tt) for m in MEM]).var(0)
    o.update({k: v[fr] for k, v in posture(d["kp"]).items()})
    return sel, o


def main():
    os.makedirs(CACHE, exist_ok=True)
    Z = {}
    for s in SEEDS:
        z = np.load(os.path.join(ROOT, f"outputs/opencap_seeds/s{s}__{CFG}.npz"))
        if s == 42:
            z0 = {k: z[k] for k in ("subject", "trial", "activity", "frame", "window", "gt_c", "aug_c", "mu_en", "var_en")}
        assert (z["frame"] == z0["frame"]).all() and (z["trial"] == z0["trial"]).all()
        Z[f"mc{s}"] = (z["mu_mc"], z["var_mc"])
    Z["en"] = (z0["mu_en"], z0["var_en"])
    n = len(z0["frame"])
    D = {k: z0[k] for k in ("subject", "trial", "activity", "frame", "window")}
    D["key"] = key = np.char.add(np.char.add(D["subject"], "/"), D["trial"])
    D["F"] = np.load(os.path.join(ROOT, "outputs/headline_numbers/frame_set_F.npy"))
    for k, (mu, var) in Z.items():
        D["e_" + k] = frame_error(mu, z0["gt_c"], L)
        D["u_" + k] = var[:, L].mean(axis=(1, 2))
    D["e_aug"] = frame_error(z0["aug_c"], z0["gt_c"], L)
    D["modaug_en"] = np.linalg.norm(z0["mu_en"][:, L] - z0["aug_c"][:, L], axis=-1).mean(1) * 1000
    pos, jobs = np.zeros(n, int), []
    for k_ in np.unique(key):
        i = np.flatnonzero(key == k_)
        i = i[np.argsort(D["frame"][i])]
        fr = D["frame"][i]
        for w in np.unique(D["window"][i]):  # the last window of a trial is anchored to its end
            j = i[D["window"][i] == w]
            f0 = D["frame"][j].min()
            pos[j] = D["frame"][j] - (f0 if f0 + 60 <= len(i) else len(i) - 60)
        s, t = k_.split("/")
        jobs.append((s, t, i, fr, {k: mu[i][:, IDX].astype(float) for k, (mu, _) in Z.items()}))
    D["pos"] = pos
    jobs.sort(key=lambda j: -len(j[2]))
    with ProcessPoolExecutor(12) as ex:
        for i, o in ex.map(one, jobs):
            for k, v in o.items():
                D.setdefault(k, np.full((n,) + v.shape[1:], np.nan))[i] = v
    np.savez(os.path.join(CACHE, "base.npz"), **D)
    print("base", n, "F", int(D["F"].sum()), len(D), "columns")


if __name__ == "__main__":
    main()
