"""LabValidation inference (HRNet, 2 cameras) with or without the initial transient of the LSTM; also for new networks.

scheme standard : windows of 60 frames as in the paper (0, 60, ..., the last one anchored to the end of the trial).
scheme overlap  : windows of 60 frames every 60 - K frames, the last one anchored to the end; frame t >= K is taken from the first
                  window in which its position is >= K, so every prediction has at least K previous frames of context.
In both schemes the first K frames of every trial are excluded, so that the two outputs have exactly the same frames.
With K = 0 both are the inference of the paper. K is NOT chosen here: it comes from training_domain/position_in_clip.py (K.json,
validation split of the training data). LabValidation results must not be computed for several values of K.

Usage:
  python results/revision/scripts/video_inference.py --counts 5 10 15 20 25 30          (only counts the excluded frames)
  python results/revision/scripts/video_inference.py --scheme overlap --k-json <dir>/K.json --out-dir <dir>
Networks: lib/paths.py (UAM_CKPT_DIR, default checkpoints/), files lstm_s<seed>.ckpt.
Output: s<seed>__HRNet__2-cameras.npz for every MC seed; the first one also holds the ensemble and its members (mu_m<seed>).
`window` and `pos_std` always refer to the standard windows; `pos` is the position in the window really used.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, ROOT)
from opencap_eval.common import window_starts  # noqa: E402

WIN, CFG = 60, "HRNet__2-cameras"


def overlap_windows(n, k):
    """[(start, first position used)]: every frame t >= k exactly once, always at a position >= k"""
    if n < WIN:
        return []
    out, done = [], k
    for s in list(range(0, n - WIN, WIN - k)) + [n - WIN]:
        out.append((s, done - s))
        done = s + WIN
    return out


def frame_rows(meta_std, per_trial, k, scheme):
    """windows to predict [(subject, trial, start)] and, per frame: window predicted, position, trial key, frame, standard window, standard position"""
    std = {}
    for w, (s, t, _, st, off) in enumerate(meta_std):
        for f in range(off, WIN):
            std[s, t, st + f] = (w, f)
    jobs, rows = [], []
    for (s, t), d in per_trial.items():
        n = len(d["t"])
        for st, off in (overlap_windows(n, k) if scheme == "overlap" else window_starts(n, WIN, "cover")):
            rows += [(len(jobs), f, s, t, st + f, *std[s, t, st + f]) for f in range(off, WIN) if st + f >= k]
            jobs.append((s, t, st))
    return jobs, rows


def predict(job):
    import torch
    from lib.paths import ckpt
    from opencap_eval.run_inference import load_model, predict_ensemble, predict_mc
    kind, seed, X, m = job
    torch.set_num_threads(2)
    dev = torch.device("cpu")
    net = load_model(ckpt(seed), dev)
    return predict_mc(net, X, dev, M=m) if kind == "mc" else predict_ensemble([net], X, dev)[0]


def counts(meta, per_trial, ks, F):
    import pandas as pd
    act = {(s, t): a for s, t, a, *_ in meta}
    x = pd.DataFrame([dict(activity=act[k], n=len(d["t"]), key="/".join(k)) for k, d in per_trial.items() if k in act])
    f = pd.Series(1, pd.MultiIndex.from_tuples(F)) if F else None
    out = []
    for a, g in list(x.groupby("activity")) + [("all", x)]:
        for k in ks:
            r = dict(activity=a, K=k, trials=len(g), median_frames=g.n.median(), trials_under_90_frames=int((g.n < 90).sum()), frames=int(g.n.sum()), excluded=int(np.minimum(g.n, k).sum()))
            r["excluded_pct"] = 100 * r["excluded"] / r["frames"]
            fr = f[f.index.get_level_values(0).isin(set(g.key))]
            left = fr[fr.index.get_level_values(1) >= k].groupby(level=0).size().reindex(g.key, fill_value=0)
            r.update(frames_F=len(fr), excluded_F=len(fr) - int(left.sum()), excluded_F_pct=100 * (1 - left.sum() / len(fr)), trials_with_under_30_F_frames_left=int((left < 30).sum()))
            out.append(r)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme", choices=["standard", "overlap"])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--k-json")
    g.add_argument("--k", type=int, help="only for tests (K = 0) or if K.json is not at hand")
    ap.add_argument("--counts", type=int, nargs="+")
    ap.add_argument("--mc-seeds", type=int, nargs="+", default=[43, 44, 45, 46, 47])
    ap.add_argument("--ens-seeds", type=int, nargs="+", default=[43, 44, 45, 46, 47])
    ap.add_argument("--mc-samples", type=int, default=50)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    from opencap_eval.common import DATA_ROOT_DEFAULT
    from opencap_eval.run_inference import build_windows
    _, meta, per = build_windows(DATA_ROOT_DEFAULT, "HRNet", "2-cameras")
    if a.counts:
        z = np.load(os.path.join(ROOT, f"outputs/opencap_seeds/s42__{CFG}.npz"))
        F = np.load(os.path.join(ROOT, "outputs/headline_numbers/frame_set_F.npy"))
        key = np.char.add(np.char.add(z["subject"], "/"), z["trial"])[F]
        c = counts(meta, per, a.counts, list(zip(key.tolist(), z["frame"][F].tolist())))
        c.to_csv(os.path.join(a.out_dir, "excluded_first_frames.csv"), index=False, float_format="%.4g")
        print(c.to_string(index=False))
        return
    k = json.load(open(a.k_json))["K"] if a.k_json else a.k
    assert a.scheme and k is not None and 0 <= k < 40, "give --scheme and K (if K.json holds null, K is undefined: stop and report)"
    if os.path.exists(os.path.join(a.out_dir, f"s{a.mc_seeds[0]}__{CFG}.npz")):
        sys.exit(f"{a.out_dir} already holds predictions: choose another folder")
    jobs, rows = frame_rows(meta, per, k, a.scheme)
    X = np.stack([per[s, t]["kp_c"][st:st + WIN] for s, t, st in jobs]).astype(np.float32)
    w, p, subj, trial, frame, sw, sp = (np.array(c) for c in zip(*rows))
    act = {(s, t): c for s, t, c, *_ in meta}
    print(f"{a.scheme}, K = {k}: {len(X)} windows, {len(rows)} frames, lowest position used {p.min()}", flush=True)
    todo = [("det", s, X, 0) for s in a.ens_seeds] + [("mc", s, X, a.mc_samples) for s in a.mc_seeds]
    with ProcessPoolExecutor(a.workers) as ex:
        R = dict(zip([(j[0], j[1]) for j in todo], ex.map(predict, todo)))
    mem = {s: R["det", s][w, p] for s in a.ens_seeds}
    st = np.stack(list(mem.values())).astype(np.float64)
    base = dict(subject=subj, trial=trial, activity=np.array([act[s, t] for s, t in zip(subj, trial)]), frame=frame, window=sw, pos_std=sp, pos=p)
    pick = lambda c: np.stack([per[s, t][c][f] for s, t, f in zip(subj, trial, frame)]).astype(np.float32)
    ens = dict(gt_c=pick("gt_c"), aug_c=pick("aug_c"), mu_en=st.mean(0).astype(np.float32), var_en=st.var(0).astype(np.float32), **{f"mu_m{s}": v for s, v in mem.items()})
    for i, s in enumerate(a.mc_seeds):
        mu, var = R["mc", s]
        np.savez(os.path.join(a.out_dir, f"s{s}__{CFG}.npz"), **base, mu_mc=mu[w, p], var_mc=var[w, p], **(ens if i == 0 else {}))
    json.dump(dict(scheme=a.scheme, K=k, k_json=a.k_json, windows=len(X), frames=len(rows), mc_seeds=a.mc_seeds, ens_seeds=a.ens_seeds, mc_samples=a.mc_samples,
                   ckpt_dir=os.environ.get("UAM_CKPT_DIR", "checkpoints"), torch_seed=0), open(os.path.join(a.out_dir, "meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
