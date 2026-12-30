"""Error of OpenCap v0.3 on video with the definition used for our networks, for the server. HRNet, 2 cameras. Output: v03_video_error.json.
Same frames (frame set F; W: frames from K0 = 19 on, S: all of F), same reference, 17 landmarks, both sides centred on their own mid-ASIS, mean distance per frame, mean over frames, bootstrap over the participants (rc_common).
v0.3 with its original inference: whole trial in one sequence, original preprocessing. The frames of W exclude its first 19 frames as well.
Control: our errors, recomputed here from cache/pred9, must be those of claims_server.json; otherwise nothing is written.
Needs: cache/pred9/HRNet__2-cameras.npz (configs9.py pred), LABVALIDATION_DIR. No training, no IK. Usage: see reproduce/3_video.sh"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from claims9 import *  # noqa: F403
sys.path.insert(0, ROOT + "/opencap_eval/oracle_keypoints")
import yaml
TOL = 0.01                                                            # mm, on the estimate and on the limits of the CI
FRAMES = dict(W=40148, S=42043)


def predict_v03(per):
    """{subject/trial: (frames, 17, 3)} in m, centred on the predicted mid-ASIS; lower-body and trunk network, as in mechanism.py"""
    from ideal import AUGMENTER_NAMES, DATA_ROOT_DEFAULT, INPUT_KEYPOINTS
    from nets import FL, KerasLSTM, L2
    from opencap_eval.common import LOWER_EXACT_IDX as L
    net = KerasLSTM(O + "/v0.3_lower"); ki = [INPUT_KEYPOINTS.index(m) for m in FL]; li = [L2.index(AUGMENTER_NAMES[i].replace("_study", "")) for i in L]; H, out = {}, {}
    for (s, t), d in per.items():
        if s not in H: H[s] = yaml.safe_load(open(f"{DATA_ROOT_DEFAULT}/{s}/sessionMetadata.yaml"))
        h, m, K = H[s]["height_m"], H[s]["mass_kg"], np.asarray(d["kp"], float); n = len(K); assert np.isfinite(K).all(), (s, t)
        X = np.concatenate([((K[:, ki] - K[:, 5:6]) / h).reshape(n, -1), np.full((n, 1), h), np.full((n, 1), m)], 1); Y = net(X[None])[0].reshape(n, -1, 3) * h
        out[f"{s}/{t}"] = (Y - Y[:, :2].mean(1, keepdims=True))[:, li]
    return out


def errors(z, P, inst):
    """{mode: (key, {name: error of every frame used, mm})}"""
    R = {}
    for m, k0 in (("W", 19), ("S", 0)):
        key, fr, t = z[m + "/key"], z[m + "/frame"], z[m + "/time"]; F = np.zeros(len(key), bool); V = np.empty((len(key), 17, 3))
        for k in np.unique(key): i = np.flatnonzero(key == k); t0 = (t[i] - fr[i] / 60).mean(); F[i] = np.isin(fr[i], np.unique(np.rint((inst[k] - t0) * 60).astype(int))); V[i] = P[k][fr[i]]
        g, det = z[m + "/gt"], z[m + "/det"].astype(np.float64); F &= fr >= k0
        R[m] = key[F], {"v0.3": frame_err(V, g)[F], **{s: frame_err(det[list(ix)].mean(0).astype(np.float32), g)[F] for s, ix in SER.items()}}
    return R


def summarise(R):
    out = {}
    for m, (key, E) in R.items():
        nm, inv = np.unique(key, return_inverse=True); si = subj_of(nm)[inv]; b = {n: pooled(e, e, si, covs=(.5,), only_risk=True)["risk@100"] for n, e in E.items()}
        out[m] = dict(frames=len(key), trials=len(nm), participants=len(np.unique(si)), error_mm={n: summ(x) for n, x in b.items()}, ours_minus_v03_mm={s: sdiff(b[s], b["v0.3"]) for s in SER},
                      v03_mean_of_trial_means_mm=summ(boot_mean(np.bincount(inv, E["v0.3"]) / np.bincount(inv), subj_of(nm))))
    return out


def main():
    ref = json.load(open(O + "/claims_server.json"))["cells"]; meta, per, _ = windows(MAIN); s, t, f = f_rows(meta, per); inst = {}
    for a, b, i in zip(s, t, f): inst.setdefault(f"{a}/{b}", []).append(per[a, b]["t"][i])
    r = summarise(errors(np.load(f"{C}/pred9/{MAIN}.npz"), predict_v03(per), {k: np.array(v) for k, v in inst.items()})); worst = 0
    for m in r:
        assert r[m]["frames"] == FRAMES[m] and r[m]["participants"] == 10, (m, r[m]["frames"], r[m]["participants"])
        for q in SER: x, y = r[m]["error_mm"][q], ref[f"{q}|{m}"]["gain50 RR, u_t"]["error_all"]; worst = max(worst, *(abs(a - b) for a, b in zip([x["estimate"], *x["ci_95"]], [y["estimate"], *y["ci_95"]])))
    assert worst <= TOL, f"our errors differ from claims_server.json by {worst:.4f} mm: nothing written"
    # Mac: qc_v03.json, target L1; other average (mean of the trial means), and frames with a finite IK residual and angles only (40,145 and 42,030)
    Q = json.load(open(O + "/qc_v03.json")); mac = {m: dict(frames=Q[f"A|{m}"]["n_frames"], mean_of_trial_means_mm=Q[f"A|{m}"]["targets"]["L1"]["mean_error"], server_minus_mac_mm=r[m]["v03_mean_of_trial_means_mm"]["estimate"] - Q[f"A|{m}"]["targets"]["L1"]["mean_error"]["estimate"]) for m in r}
    json.dump(dict(meta=dict(n_boot=B, seed=SEED, configuration=MAIN, landmarks=17, average="mean over frames, as Table 1", v03_inference="whole trial, one sequence", v03_windows="none: keypoints of the whole released trial, resampled to 60 Hz, one LSTM sequence from its first frame; only the frames scored are selected afterwards",
        v03_preprocessing="15 keypoints minus midHip, divided by height; height (m) and mass (kg) appended; training mean and SD; output times height (opencap-core e5d29f1, utilsAugmenter.py)", control_max_difference_mm=float(worst)), mac_qc_v03=mac, **r), open(O + "/v03_video_error.json", "w"), indent=1); print("control: max difference from claims_server.json", f"{worst:.5f} mm"); print("Mac", mac)
    for m in r: print(m, r[m]["frames"], "frames", {n: "%.2f [%.2f, %.2f]" % (x["estimate"], *x["ci_95"]) for n, x in r[m]["error_mm"].items()}, "ours - v0.3", {n: "%.2f [%.2f, %.2f]" % (x["estimate"], *x["ci_95"]) for n, x in r[m]["ours_minus_v03_mm"].items()})


if __name__ == "__main__": main()
