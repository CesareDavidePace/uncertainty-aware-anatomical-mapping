"""Error, uncertainty and ranking by position in the 60-frame clip (training domain, CPU).
The LSTM is causal and starts every clip from a zero state: do the first frames drive the uncertainty and the rankings?

1) VALIDATION split: curves by position and choice of K, the number of initial frames without enough context.
   RULE (fixed on 2026-12-22, before computing any validation curve):
     curves = mean over all validation frames at position p of: MC-dropout variance (mean of the seeds), ensemble variance,
              MC error (mean of the seeds), ensemble error; 17 lower-body and trunk landmarks;
     steady value of a curve = its mean over positions 40-59;
     K = smallest k such that every curve stays within +-10% of its steady value at all positions p >= k.
     The same K is used for every method. If K >= 40 the steady state is not reached: K is undefined, stop and report.
   LabValidation is never used to choose K. K = 19 from the published networks also holds for the
     retrained ones (decided on 2026-12-22, before training them); the rule applied to their own curves is only a sensitivity.
2) TEST split: error, variance and rho with all frames and without the first K, always on the same frames for all methods.
   rho within clip, within dataset (percentiles inside each dataset, pooled) and global. Difference ensemble - MC: bootstrap over
   subjects (1,000 resamples, seed 20260727) for the within-clip rho.

Usage (server, repository root):
  python training_domain/position_in_clip.py --out results/revision/position_published [--workers 6 --threads 2]
Networks: --models-json (a list of networks, not distributed) or --ckpt-dir with lstm_s<seed>.ckpt.
MC dropout: every seed, 50 samples; ensemble: --ens-seeds (default 43-47).
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default=os.environ.get("ENHANCER_DATA_DIR"))
ap.add_argument("--models-json", default="outputs/revision2_final/final_models.json")
ap.add_argument("--ckpt-dir")
ap.add_argument("--mc-seeds", type=int, nargs="+", default=[43, 44, 45, 46, 47])
ap.add_argument("--ens-seeds", type=int, nargs="+", default=[43, 44, 45, 46, 47])
ap.add_argument("--mc-samples", type=int, default=50)
ap.add_argument("--workers", type=int, default=6)
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--max-clips", type=int, help="only to test the script")
ap.add_argument("--out", required=True)
a = ap.parse_args()
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = str(a.threads)
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lib.data.amass.amass_data_module import AMASSDataReader  # noqa: E402
from training_domain.analyze_composition import EXACT17, stratified, within_clip_rho  # noqa: E402

STEADY, TOL, K_MAX, CUTS = slice(40, 60), 0.10, 40, (5, 10, 19, 20)


def choose_k(curves):
    """rule of the docstring; curves: name -> (60,)"""
    inside = np.all([np.abs(c / c[STEADY].mean() - 1) <= TOL for c in curves.values()], axis=0)
    outside = np.flatnonzero(~inside)
    k = 0 if len(outside) == 0 else int(outside[-1]) + 1
    return k if k < K_MAX else None


def checkpoints():
    if a.ckpt_dir:
        return {s: os.path.join(a.ckpt_dir, f"lstm_s{s}.ckpt") for s in set(a.mc_seeds) | set(a.ens_seeds)}
    out = {}
    for m in json.load(open(ROOT / a.models_json)):
        if m["name"].startswith("lstm_mc_canon_s"):
            out[int(m["name"].rsplit("_s", 1)[1])] = str(ROOT / m["ckpts"][0])
    return out


def load_split(D):
    """clips of the validation and test splits: keypoints, landmarks, validity, dataset, dataset:subject"""
    names = sorted(d[3:-12] for d in os.listdir(D) if d.startswith("h5_") and d.endswith("_60_openpose"))
    parts = {"val": [], "test": []}
    for n in names:
        _, val, test = AMASSDataReader(D, datasets_to_use=[n], label_order="canonical").get_sliced_data()
        for k, p in (("val", val), ("test", test)):
            if p is None:
                continue
            X, Y = p[0].reshape(-1, 60, 20, 3).astype(np.float32), p[1].reshape(-1, 60, 43, 3)[:, :, EXACT17].astype(np.float32)
            X[(X == -1).all(-1)] = 0
            assert not (Y == -1).all(-1).any(), n  # the 17 landmarks exist in every clip
            if a.max_clips:
                i = np.random.default_rng(0).permutation(len(X))[:a.max_clips]
                X, Y, p = X[i], Y[i], (None, None, np.asarray(p[2])[i])
            parts[k].append((X, Y, np.full(len(X), n), np.array([f"{n}:{s}" for s in p[2]])))
    return {k: [np.concatenate(v) for v in zip(*ps)] for k, ps in parts.items()}


def run(job):
    """one network on both splits: deterministic prediction and MC-dropout mean / variance (17 landmarks)"""
    seed, path, files, mc = job
    torch.set_num_threads(a.threads)
    from lib.inference.mc_dropout import mc_dropout_predict
    from lib.model.pose_baseline import PoseBaselinePL
    m = PoseBaselinePL.load_from_checkpoint(path, map_location="cpu").eval()
    out, t0 = {}, time.time()
    for split, f in files.items():
        X, Y = np.load(f + "_x.npy", mmap_mode="r"), np.load(f + "_y.npy", mmap_mode="r")
        det, U, E = [], [], []
        torch.manual_seed(0)
        for i in range(0, len(X), 256):
            x = torch.from_numpy(np.array(X[i:i + 256]))
            m.eval()
            with torch.no_grad():
                o = m(x)
            det.append((o[0] if isinstance(o, (tuple, list)) else o)[:, :, EXACT17].numpy())
            if mc:
                mu, _, _, var = mc_dropout_predict(m, x, mc_samples=a.mc_samples, clamp_min=getattr(m, "log_var_min", -10.0),
                                                   clamp_max=getattr(m, "log_var_max", 10.0), eps=getattr(m, "var_eps", 1e-6))
                U.append(var[:, :, EXACT17].mean((-1, -2)).numpy())
                E.append(np.linalg.norm(mu[:, :, EXACT17].numpy() - Y[i:i + 256], axis=-1).mean(-1) * 1000)
        np.save(f"{f}_det_{seed}.npy", np.concatenate(det))
        out[split] = (np.concatenate(U), np.concatenate(E)) if mc else None
        print(f"seed {seed} {split}: {len(X)} clips, {time.time() - t0:.0f} s", flush=True)
    return seed, out


def boot(v, subj, B=1000):
    v, (s, i) = np.asarray(v, float), np.unique(subj, return_inverse=True)
    ok = np.isfinite(v)
    S, N = np.bincount(i[ok], v[ok], len(s)), np.bincount(i[ok], minlength=len(s))
    W = np.random.default_rng(20260727).multinomial(len(s), np.ones(len(s)) / len(s), size=B)
    return float(v[ok].mean()), *[float(x) for x in np.percentile((W @ S) / (W @ N), [2.5, 97.5])]


def clip_rho(U, E):
    r, ok = within_clip_rho(U, E)
    out = np.full(len(U), np.nan)
    out[ok] = r
    return out


def main():
    import csv
    import tempfile
    os.makedirs(a.out, exist_ok=True)
    ck = checkpoints()
    miss = [ck.get(s) for s in set(a.mc_seeds) | set(a.ens_seeds) if not os.path.exists(ck.get(s, ""))]
    assert not miss, f"missing checkpoints: {miss}"
    data = load_split(a.data_dir)
    with tempfile.TemporaryDirectory(dir=a.out) as tmp:
        files = {}
        for k, (X, Y, _, _) in data.items():
            files[k] = os.path.join(tmp, k)
            np.save(files[k] + "_x.npy", X)
            np.save(files[k] + "_y.npy", Y)
        jobs = [(s, ck[s], files, s in a.mc_seeds) for s in sorted(set(a.mc_seeds) | set(a.ens_seeds))]
        with ProcessPoolExecutor(a.workers) as ex:
            res = dict(ex.map(run, jobs))
        R = {}
        for k, (X, Y, ds, sb) in data.items():
            P = np.stack([np.load(f"{files[k]}_det_{s}.npy") for s in a.ens_seeds])
            U = {"ensemble": P.var(0).mean((-1, -2))}
            E = {"ensemble": np.linalg.norm(P.mean(0) - Y, axis=-1).mean(-1) * 1000}
            for s in a.mc_seeds:
                U[f"mc{s}"], E[f"mc{s}"] = res[s][k]
            R[k] = (U, E, ds, sb)
    mcs = [f"mc{s}" for s in a.mc_seeds]
    curves = {}
    for k, (U, E, *_) in R.items():
        curves[k] = {"MC variance": np.mean([U[m].mean(0) for m in mcs], 0), "ensemble variance": U["ensemble"].mean(0),
                     "MC error": np.mean([E[m].mean(0) for m in mcs], 0), "ensemble error": E["ensemble"].mean(0)}
        with open(os.path.join(a.out, f"curves_{k}.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["position"] + list(curves[k]) + [n + " / steady" for n in curves[k]])
            for p in range(60):
                w.writerow([p] + [float(c[p]) for c in curves[k].values()] + [float(c[p] / c[STEADY].mean()) for c in curves[k].values()])
    K = choose_k(curves["val"])
    each = {n: choose_k({n: c}) for n, c in curves["val"].items()}
    json.dump(dict(K=K, K_of_each_curve=each, rule=__doc__.split("RULE")[1].split("2) TEST")[0], validation_clips=len(R["val"][2]), mc_seeds=a.mc_seeds, ens_seeds=a.ens_seeds,
                   checkpoints={str(k): v for k, v in ck.items()}), open(os.path.join(a.out, "K.json"), "w"), indent=1)
    print(f"\nK = {K}   (each curve alone: {each})")
    for n, c in curves["val"].items():
        print(f"  {n:18s} position 0,1,2,5,10,15,20,30,39 / steady: " + " ".join(f"{c[p] / c[STEADY].mean():.2f}" for p in (0, 1, 2, 5, 10, 15, 20, 30, 39)))
    if K is None:
        print("K UNDEFINED by the rule: stop here and report. The test tables below use only the descriptive cuts.")
    U, E, ds, sb = R["test"]
    rows = []
    for cut in sorted({0, *CUTS} | ({K} if K is not None else set())):
        C = {m: clip_rho(U[m][:, cut:], E[m][:, cut:]) for m in U}
        st = {m: stratified(U[m][:, cut:], E[m][:, cut:], ds) for m in U}
        glob = {m: float(np.corrcoef(*[np.argsort(np.argsort(v[m][:, cut:].ravel())) for v in (U, E)])[0, 1]) for m in U}
        mc = np.nanmean([C[m] for m in mcs], 0)
        for lab, ms, c in (("ensemble", ["ensemble"], C["ensemble"]), ("MC (mean of seeds)", mcs, mc), ("ensemble - MC", None, C["ensemble"] - mc)) + tuple((m, [m], C[m]) for m in mcs):
            e, lo, hi = boot(c, sb)
            r = dict(first_frames_removed=cut, is_K=cut == K, model=lab, rho_clip=e, rho_clip_low=lo, rho_clip_high=hi)
            f = lambda g: float(np.mean([g(m) for m in ms])) if ms else float(g("ensemble") - np.mean([g(m) for m in mcs]))
            r.update(rho_dataset=f(lambda m: st[m]["within_dataset_pooled_percentile_rho"]), rho_global=f(lambda m: glob[m]), error_mm=f(lambda m: E[m][:, cut:].mean()),
                     variance_m2=f(lambda m: U[m][:, cut:].mean()), n_clips=len(ds), n_frames=int(U["ensemble"][:, cut:].size), n_subjects=len(np.unique(sb)))
            rows.append(r)
    with open(os.path.join(a.out, "test_with_without_first_frames.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("\nTEST split")
    for r in rows:
        if not r["model"].startswith("mc"):
            print(f"  removed {r['first_frames_removed']:2d}{' (K)' if r['is_K'] else '    '} {r['model']:20s} rho clip {r['rho_clip']:.3f} [{r['rho_clip_low']:.3f}, {r['rho_clip_high']:.3f}]"
                  f"  rho dataset {r['rho_dataset']:.3f}  rho global {r['rho_global']:.3f}  error {r['error_mm']:.2f} mm")


if __name__ == "__main__":
    main()
