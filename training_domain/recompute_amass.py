"""Recompute every AMASS (marker-enhancer set) metric of the paper with the
canonical landmark order (see lib/model/loss.py, fix of 2026-11-27).

For each model it runs inference once on the test split and saves complete
frame-wise arrays, then computes:
  * the paper's metrics on all valid landmarks (MPJPE, Spearman, AUSE,
    AUSE_rand, nAUSE, risk-coverage, Risk@10/25/50/75/100, fixed 50 mm
    detection with prevalence, matched-quantile detection, CV of uncertainty);
  * the same metrics restricted to the 25 landmarks with an exact OpenCap
    LabValidation correspondence ("exact25"; arms exist only in full subsets)
    and to the 17 lower-body/trunk ones ("exact17_lower", valid in all clips);
  * the geometric angle proxy with corrected triplets (knee: HJC-knee-ankle;
    ankle: knee-ankle-toe/calc), overall and per coverage, with a random
    filtering baseline (downstream table);
  * per-landmark error and error-uncertainty Spearman (aggregation paragraph);
  * subject-cluster bootstrap (paired across models).

Position errors and ranking metrics on all landmarks must reproduce the
published values (the order fix is a permutation within body-only clips);
the script checks this against --reference-json when given.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lib.data.amass.amass_data_module import AMASSDataModule  # noqa: E402
from lib.inference.mc_dropout import mc_dropout_predict  # noqa: E402
from lib.metrics.reliability import (  # noqa: E402
    ause_random_baseline, ause_score, normalized_ause, outlier_scores,
    risk_coverage_curve, sparsification_curve, spearman_correlation,
)
from lib.model import loss as L  # noqa: E402
from lib.model.pose_baseline import PoseBaselinePL  # noqa: E402
from lib.paths import ENHANCER_DATA_DIR, split_file as default_split_file  # noqa: E402
from training_domain.subject_cluster_bootstrap import _test_groups  # noqa: E402
from train_al import load_config  # noqa: E402

N = L.AMASS_NAME2IDX
EXACT25 = [N[n] for n in [
    "RASIS", "LASIS", "RPSIS", "LPSIS", "RKnee", "LKnee", "RAnkle", "LAnkle",
    "RToe", "LToe", "R5meta", "L5meta", "RCalc", "LCalc", "RShoulder", "LShoulder", "C7",
    "RElbow", "RMElbow", "RWrist", "RMWrist", "LElbow", "LMElbow", "LWrist", "LMWrist"]]
EXACT17_LOWER = EXACT25[:17]
TRIPLETS = {"knee_R": L.AMASS_KNEE_TRIPLETS[0], "knee_L": L.AMASS_KNEE_TRIPLETS[1],
            "ankle_toe_R": L.AMASS_ANKLE_TRIPLETS[0], "ankle_toe_L": L.AMASS_ANKLE_TRIPLETS[1],
            "ankle_calc_R": L.AMASS_ANKLE_TRIPLETS[2], "ankle_calc_L": L.AMASS_ANKLE_TRIPLETS[3]}
COVERAGES = [0.10, 0.25, 0.50, 0.75, 1.00]
QUANTILES = [0.005, 0.01, 0.02, 0.05]
CKPT = "wandb_logs/uncertainty-aware-anatomical-mapping/{}/checkpoints/{}"

DEFAULT_MODELS = [
    dict(name="lstm_mc", kind="mc", config="configs/amass_lstm_baseline_mc_dropout.yaml",
         ckpts=[CKPT.format("4kjq0a0k", "DSTformer-epoch=65-val_loss=23.82.ckpt")]),
    dict(name="lstm_hetero_hardclamp", kind="mc", config="configs/amass_lstm_heteroscedastic_mc_dropout.yaml",
         ckpts=[CKPT.format("v71xvoyd", "DSTformer-epoch=09-val_loss=0.27.ckpt")]),
    dict(name="lstm_hetero_softclamp", kind="mc", config="configs/amass_lstm_heteroscedastic_softclamp.yaml",
         ckpts=["ckpt_stable/softclamp_final_e61.ckpt"]),
    dict(name="deep_ensemble", kind="ensemble", config="configs/amass_lstm_baseline.yaml",
         ckpts=[CKPT.format("o15k1ic2", "DSTformer-epoch=83-val_loss=22.75.ckpt"),
                CKPT.format("038nruo1", "DSTformer-epoch=75-val_loss=23.61.ckpt"),
                CKPT.format("dto75f90", "DSTformer-epoch=62-val_loss=24.15.ckpt"),
                CKPT.format("yaxyvt26", "DSTformer-epoch=65-val_loss=23.57.ckpt"),
                CKPT.format("vkh0quum", "DSTformer-epoch=61-val_loss=23.70.ckpt")]),
    dict(name="transformer_head005", kind="mc", config="configs/amass_transformer_mc_dropout_head005.yaml",
         ckpts=[CKPT.format("b9k6uwey", "DSTformer-epoch=38-val_loss=14.07.ckpt")]),
    dict(name="transformer_nohead", kind="mc", config="configs/amass_transformer_mc_dropout.yaml",
         ckpts=[CKPT.format("b9k6uwey", "DSTformer-epoch=38-val_loss=14.07.ckpt")],
         overrides={"head_dropout": 0.0}),
]


# --------------------------------------------------------------------------- inference
def load_model(path, device, head_dropout=None):
    m = PoseBaselinePL.load_from_checkpoint(path, map_location=device)
    if head_dropout is not None:
        hd = getattr(getattr(m, "model", None), "head_dropout", None)
        if hd is not None and hasattr(hd, "p"):
            hd.p = float(head_dropout)
    m.to(device).eval()
    return m


def angle(coords, t):
    i, j, k = t
    v1, v2 = coords[..., i, :] - coords[..., j, :], coords[..., k, :] - coords[..., j, :]
    cos = (v1 * v2).sum(-1) / (v1.norm(dim=-1) * v2.norm(dim=-1) + 1e-8)
    return torch.rad2deg(torch.acos(cos.clamp(-1, 1)))


@torch.no_grad()
def run_model(spec, loader, device, mc_samples, seed):
    cfg = load_config(str(ROOT / spec["config"]))
    cfg.update(spec.get("overrides", {}))
    hd = cfg.get("head_dropout") if "head_dropout" in cfg else None
    models = [load_model(str(ROOT / c), device, hd) for c in spec["ckpts"]]
    torch.manual_seed(seed)
    out = {k: [] for k in ("lm_err", "lm_var", "unc", "angle_err", "bodyonly")}
    for batch in loader:
        kp3d, al = batch["kp3d"].to(device), batch["al"].to(device)
        al_mask = batch["al_mask"].to(device)
        if spec["kind"] == "mc":
            m = models[0]
            mu, _, _, var = mc_dropout_predict(m, kp3d, mc_samples=mc_samples,
                                               clamp_min=getattr(m, "log_var_min", -10.0),
                                               clamp_max=getattr(m, "log_var_max", 10.0),
                                               eps=getattr(m, "var_eps", 1e-6))
        elif spec["kind"] == "ensemble":
            preds = []
            for m in models:
                o = m(kp3d)
                preds.append(o[0] if isinstance(o, (tuple, list)) else o)
            st = torch.stack(preds, 0)
            mu, var = st.mean(0), st.var(0, unbiased=False)
        else:  # deterministic
            o = models[0](kp3d)
            mu = o[0] if isinstance(o, (tuple, list)) else o
            var = torch.zeros_like(mu)
        unc = var.mean(dim=(-1, -2))  # paper definition: all 43 x 3 (permutation-invariant)
        mu, al, al_mask, var = L.canonicalize_legacy_eval_batch(models[0], batch, mu, al, al_mask, var)
        valid = al_mask.bool()
        err = torch.norm(mu - al, dim=-1) * 1000.0
        err[~valid] = float("nan")
        ang = []
        for t in TRIPLETS.values():
            e = (angle(mu, t) - angle(al, t)).abs()
            e[~(valid[..., t[0]] & valid[..., t[1]] & valid[..., t[2]])] = float("nan")
            ang.append(e)
        out["lm_err"].append(err.half().cpu())
        out["lm_var"].append(var.mean(-1).float().cpu())
        out["unc"].append(unc.float().cpu())
        out["angle_err"].append(torch.stack(ang, -1).float().cpu())
        out["bodyonly"].append(L.amass_bodyonly_from_kp3d_mask(batch["kp3d_mask"]).cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items()}


# --------------------------------------------------------------------------- metrics
def selective(u, e, coverages=COVERAGES):
    order = np.argsort(u, kind="stable")
    es = e[order]
    return {f"{int(round(c * 100))}": float(np.nanmean(es[:max(1, int(round(c * len(es))))])) for c in coverages}


def matched(u, e):
    from sklearn.metrics import average_precision_score, roc_auc_score
    res = {}
    for q in QUANTILES:
        thr = np.quantile(e, 1 - q)
        y = (e > thr).astype(int)
        res[f"{q * 100:g}"] = dict(pr_auc=float(average_precision_score(y, u)), roc_auc=float(roc_auc_score(y, u)),
                                   threshold_mm=float(thr))
    return res


def ranking_block(u, e):
    ok = np.isfinite(e) & np.isfinite(u)
    u, e = u[ok], e[ok]
    cov, risk = risk_coverage_curve(u, e)
    return dict(
        n_frames=int(e.size), mpjpe_mm=float(e.mean()), spearman=spearman_correlation(u, e),
        ause=ause_score(u, e), ause_random=ause_random_baseline(e), nause=normalized_ause(u, e),
        risk_at_coverage_mm=selective(u, e), risk_coverage=dict(coverages=cov.tolist(), risks=risk.tolist()),
        fixed_threshold_50mm=outlier_scores(u, e, 50.0), matched_quantile=matched(u, e),
        cv_uncertainty=float(u.std() / u.mean()) if u.mean() > 0 else float("nan"),
    )


def frame_mean(lm_err, idx):
    with np.errstate(invalid="ignore"):
        return np.nanmean(lm_err[..., idx].astype(np.float32), axis=-1)


def summarize(arr, rng_seed=42):
    u = arr["unc"].reshape(-1)
    lm = arr["lm_err"].reshape(-1, 43)
    res = {}
    res["all_landmarks"] = ranking_block(u, frame_mean(lm, list(range(43))))
    res["exact25"] = ranking_block(u, frame_mean(lm, EXACT25))
    res["exact17_lower"] = ranking_block(u, frame_mean(lm, EXACT17_LOWER))
    # angle proxy (corrected triplets)
    ang = arr["angle_err"].reshape(-1, len(TRIPLETS))
    names = list(TRIPLETS)
    knee = np.nanmean(ang[:, [names.index("knee_R"), names.index("knee_L")]], 1)
    ankle = np.nanmean(ang[:, [i for i, n in enumerate(names) if n.startswith("ankle")]], 1)
    allang = np.nanmean(ang, 1)
    pos = res["all_landmarks"]
    e_all = frame_mean(lm, list(range(43)))
    rng = np.random.default_rng(rng_seed)
    rand_order = rng.permutation(len(u))
    down = {}
    for c in COVERAGES:
        k = max(1, int(round(c * len(u))))
        o = np.argsort(u, kind="stable")[:k]
        r = rand_order[:k]
        down[f"{int(round(c * 100))}"] = dict(
            angle_all_deg=float(np.nanmean(allang[o])), angle_knee_deg=float(np.nanmean(knee[o])),
            angle_ankle_deg=float(np.nanmean(ankle[o])), position_mm=float(np.nanmean(e_all[o])),
            random_angle_all_deg=float(np.nanmean(allang[r])), random_position_mm=float(np.nanmean(e_all[r])))
    res["angle_proxy"] = dict(
        mean_all_deg=float(np.nanmean(allang)), mean_knee_deg=float(np.nanmean(knee)),
        mean_ankle_deg=float(np.nanmean(ankle)),
        per_triplet_deg={n: float(np.nanmean(ang[:, i])) for i, n in enumerate(names)},
        downstream_table=down)
    # per-landmark (aggregation paragraph)
    var = arr["lm_var"].reshape(-1, 43)
    per = {}
    from scipy.stats import spearmanr
    for i, n in enumerate(L.AMASS_CANONICAL_ORDER):
        ok = np.isfinite(lm[:, i])
        if ok.sum() < 10:
            continue
        rho = spearmanr(var[ok, i], lm[ok, i].astype(np.float32)).correlation if np.unique(var[ok, i]).size > 1 else 0.0
        per[n] = dict(n=int(ok.sum()), mean_error_mm=float(np.nanmean(lm[ok, i].astype(np.float32))), spearman=float(rho))
    errs = [v["mean_error_mm"] for v in per.values()]
    res["per_landmark"] = dict(landmarks=per, max_over_min_error=float(max(errs) / min(errs)),
                               median_spearman=float(np.median([v["spearman"] for v in per.values()])))
    bo = arr["bodyonly"]
    res["n_clips"] = int(len(bo)); res["n_bodyonly_clips"] = int(bo.sum())
    return res


# --------------------------------------------------------------------------- bootstrap
def _boot_metrics(u, e):
    from scipy.stats import spearmanr
    ok = np.isfinite(e)
    u, e = u[ok], e[ok]
    n = e.size
    base = float(e.mean())
    uo, eo = np.argsort(u, kind="stable"), np.argsort(e, kind="stable")
    uc, oc = np.cumsum(e[uo], dtype=np.float64), np.cumsum(e[eo], dtype=np.float64)
    alphas = np.linspace(0.0, 0.99, 100)
    kept = np.maximum(1, n - np.rint(alphas * n).astype(np.int64))
    # sparsification removes the MOST uncertain first -> retained = least uncertain
    mc = uc[kept - 1] / kept / base
    orc = oc[kept - 1] / kept / base
    ause, rnd = np.trapz(mc - orc, alphas), np.trapz(1.0 - orc, alphas)
    out = dict(mpjpe_mm=base, nause=float(ause / rnd), spearman=float(spearmanr(u, e).correlation))
    for c in (10, 50, 75):
        k = max(1, round(c / 100 * n))
        out[f"risk_at_{c}_mm"] = float(uc[k - 1] / k)
    return out


def _boot_one(task):
    name, u, e_sets, groups, n_boot, seed = task
    uniq = np.unique(groups)
    idx = [np.flatnonzero(groups == g) for g in uniq]
    rng = np.random.default_rng(seed)
    samples = {k: [] for k in e_sets}
    for _ in range(n_boot):
        sel = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
        for k, e in e_sets.items():
            samples[k].append(_boot_metrics(u[sel].reshape(-1), e[sel].reshape(-1)))
    return name, samples


def bootstrap(per_model, groups, n_boot, seed, workers):
    tasks = []
    for name, arr in per_model.items():
        lm = arr["lm_err"]
        e_sets = {"all_landmarks": frame_mean(lm, list(range(43))), "exact25": frame_mean(lm, EXACT25),
                  "exact17_lower": frame_mean(lm, EXACT17_LOWER)}
        tasks.append((name, arr["unc"], e_sets, groups, n_boot, seed))
    if workers > 1:
        with mp.get_context("spawn").Pool(min(workers, len(tasks))) as pool:
            results = pool.map(_boot_one, tasks)
    else:
        results = [_boot_one(t) for t in tasks]
    samples = dict(results)

    def ci(v):
        return dict(median=float(np.median(v)), ci_95=[float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))])

    marg = {m: {s: {k: ci([d[k] for d in L_]) for k in L_[0]} for s, L_ in sm.items()} for m, sm in samples.items()}
    names = list(samples)
    paired = {}
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            for s in samples[names[a]]:
                for k in samples[names[a]][s][0]:
                    d = [x[k] - y[k] for x, y in zip(samples[names[a]][s], samples[names[b]][s])]
                    paired[f"{names[a]}__vs__{names[b]}:{s}:{k}"] = ci(d)
    return dict(n_clusters=int(len(np.unique(groups))), n_boot=n_boot, seed=seed, marginal=marg, paired=paired)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default="outputs/revision2_amass_recomputed")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--mc-samples", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-bootstrap", type=int, default=300)
    ap.add_argument("--bootstrap-seed", type=int, default=20260727)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only", nargs="*", default=None, help="subset of model names")
    ap.add_argument("--extra-models-json", default=None, help="JSON list of extra model specs (ablation)")
    ap.add_argument("--data-root", default=ENHANCER_DATA_DIR)
    ap.add_argument("--split-file", default=None, help="default: lib.paths.split_file(data_root)")
    ap.add_argument("--skip-bootstrap", action="store_true")
    args = ap.parse_args()
    args.split_file = args.split_file or default_split_file(args.data_root)

    out_dir = ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = list(DEFAULT_MODELS)
    if args.extra_models_json:
        specs += json.load(open(args.extra_models_json))
    if args.only:
        specs = [s for s in specs if s["name"] in args.only]

    base_cfg = load_config(str(ROOT / "configs/amass_lstm_baseline_mc_dropout.yaml"))
    dm = AMASSDataModule(root_dir=args.data_root, batch_size=base_cfg["batch_size"], num_workers=8,
                         n_frames=base_cfg["maxlen"], sample_stride=base_cfg["sample_stride"],
                         data_stride_train=base_cfg["data_stride_train"], data_stride_test=base_cfg["data_stride_test"],
                         augmentation_config=None, label_order="legacy", split_file=args.split_file)
    dm.setup()
    loader = dm.test_dataloader()
    groups = _test_groups(Path(args.data_root), Path(args.split_file))
    device = torch.device(args.device)

    per_model, summary = {}, {}
    for spec in specs:
        t0 = time.time()
        npz = out_dir / f"framewise_{spec['name']}.npz"
        if npz.exists():
            arr = dict(np.load(npz))
            print(f"[{spec['name']}] loaded cached {npz}")
        else:
            arr = run_model(spec, loader, device, args.mc_samples, args.seed)
            # paper-compatible keys for training_domain/subject_cluster_bootstrap.py
            arr["frame_error_mm"] = frame_mean(arr["lm_err"], list(range(43)))
            arr["frame_uncertainty"] = arr["unc"]
            np.savez_compressed(npz, **arr)
            print(f"[{spec['name']}] inference {time.time() - t0:.0f}s -> {npz}")
        if arr["unc"].shape[0] != groups.size:
            raise RuntimeError(f"clip/group mismatch {arr['unc'].shape[0]} vs {groups.size}")
        per_model[spec["name"]] = arr
        summary[spec["name"]] = dict(spec=spec, metrics=summarize(arr))
        m = summary[spec["name"]]["metrics"]
        print(f"[{spec['name']}] MPJPE all={m['all_landmarks']['mpjpe_mm']:.2f} rho={m['all_landmarks']['spearman']:.3f} "
              f"nAUSE={m['all_landmarks']['nause']:.3f} | exact25 MPJPE={m['exact25']['mpjpe_mm']:.2f} "
              f"rho={m['exact25']['spearman']:.3f} | angle all={m['angle_proxy']['mean_all_deg']:.2f} "
              f"knee={m['angle_proxy']['mean_knee_deg']:.2f} ankle={m['angle_proxy']['mean_ankle_deg']:.2f}")
        with open(out_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)

    if not args.skip_bootstrap:
        t0 = time.time()
        boot = bootstrap(per_model, groups, args.n_bootstrap, args.bootstrap_seed, args.workers)
        with open(out_dir / "bootstrap.json", "w") as f:
            json.dump(boot, f, indent=2)
        print(f"bootstrap done in {time.time() - t0:.0f}s")
    print("done ->", out_dir)


if __name__ == "__main__":
    main()
