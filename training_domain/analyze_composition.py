"""TASK 2 – composition effects in the AMASS (marker-enhancer) ranking metrics.

For each model's frame-wise arrays (recompute_amass.py .npz) it computes:
  A) global ranking metrics, with the paper uncertainty (variance averaged over
     all 43x3 outputs) and with a "valid-only" uncertainty (variance averaged
     only over the landmarks that have ground truth in that clip, i.e. without
     the unsupervised arm outputs of body-only clips);
  B) the same metrics separately for full and body-only clips, and per sub-dataset;
  C) stratified rank correlations that are insensitive to composition effects:
     within-dataset (pooled over datasets), within-clip (60 frames), between-clip
     and between-dataset;
  D) the 10% most confident frames: composition by sub-dataset / clip type /
     movement label (if infoData has one), error vs the dataset mean, per-landmark
     errors, and the error by uncertainty decile, to explain the non-monotonic
     risk-coverage curve (Risk@10 > Risk@50 in the canonical seeds).

CPU only. Usage (server, repo root):
  python training_domain/analyze_composition.py --out outputs/revision2_composition \
      lstm_mc=outputs/revision2_seeds/framewise_lstm_mc.npz \
      lstm_mc_canon_s42=outputs/revision2_seeds/framewise_lstm_mc_canon_s42.npz ...
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lib.metrics.reliability import normalized_ause  # noqa: E402
from lib.paths import ENHANCER_DATA_DIR, split_file as default_split_file  # noqa: E402
from lib.model import loss as L  # noqa: E402

COV = (0.10, 0.25, 0.50, 0.75, 1.00)
BODYONLY_EXPECTED = {"dataset1", "dataset7", "dataset9", "dataset25", "dataset26"}
LANDMARKS = list(L.AMASS_CANONICAL_ORDER)
_N = L.AMASS_NAME2IDX
EXACT25 = [_N[n] for n in [
    "RASIS", "LASIS", "RPSIS", "LPSIS", "RKnee", "LKnee", "RAnkle", "LAnkle",
    "RToe", "LToe", "R5meta", "L5meta", "RCalc", "LCalc", "RShoulder", "LShoulder", "C7",
    "RElbow", "RMElbow", "RWrist", "RMWrist", "LElbow", "LMElbow", "LWrist", "LMWrist"]]
EXACT17 = EXACT25[:17]  # lower body + trunk: ground truth in every clip (full and body-only)


# --------------------------------------------------------------------------- clip metadata
def clip_metadata(data_root: Path, split_file: Path):
    """Per test clip: dataset, subject and any per-clip string field of infoData.
    Same traversal as training_domain/subject_cluster_bootstrap._test_groups (os.listdir order)."""
    split = np.load(split_file, allow_pickle=True).item()
    rows, key_report = [], {}
    for directory in [n for n in os.listdir(data_root) if n.startswith("h5_") and n.endswith("_60_openpose")]:
        ds = directory[3:-12]
        p = data_root / directory / "infoData.npy"
        if ds not in split or not p.exists():
            continue
        raw = np.load(p, allow_pickle=True)
        info = raw.item() if isinstance(raw, np.ndarray) and raw.dtype == object and raw.shape == () else raw
        n_all = len(info["scalefactors"])
        key_report[ds] = {k: f"{type(v).__name__} {getattr(v, 'shape', '')} {getattr(v, 'dtype', '')} "
                             f"e.g. {str(np.asarray(v).ravel()[:3].tolist())[:120]}" for k, v in info.items()}
        keep = np.flatnonzero(info["scalefactors"] == 1.0)
        subjects = np.asarray(info["subjects"])[keep]
        sel = np.isin(subjects, list(set(split[ds].get("test", []))))
        extra = {k: np.asarray(v)[keep][sel] for k, v in info.items()
                 if k not in ("scalefactors", "subjects") and hasattr(v, "__len__") and len(v) == n_all
                 and np.asarray(v).ndim == 1}
        for i, s in enumerate(subjects[sel]):
            rows.append(dict(dataset=ds, subject=f"{ds}:{s}", **{k: str(v[i]) for k, v in extra.items()}))
    return rows, key_report


# --------------------------------------------------------------------------- metrics
def selective(u, e):
    o = np.argsort(u, kind="stable")
    es = e[o]
    return {f"{int(round(c * 100))}": float(es[:max(1, int(round(c * len(es))))].mean()) for c in COV}


def block(u, e):
    ok = np.isfinite(u) & np.isfinite(e)
    u, e = u[ok], e[ok]
    if e.size < 20 or np.all(u == u[0]):
        return dict(n=int(e.size), mpjpe_mm=float(e.mean()) if e.size else None)
    return dict(n=int(e.size), mpjpe_mm=float(e.mean()), mean_unc=float(u.mean()),
                spearman=float(spearmanr(u, e).correlation), nause=float(normalized_ause(u, e)),
                risk_at_coverage_mm=selective(u, e))


def within_clip_rho(U, E):
    """Spearman over the 60 frames of each clip; clips with constant u or e skipped."""
    ok = np.isfinite(U).all(1) & np.isfinite(E).all(1) & (U.std(1) > 0) & (E.std(1) > 0)
    ru, re = rankdata(U[ok], axis=1), rankdata(E[ok], axis=1)
    ru -= ru.mean(1, keepdims=True); re -= re.mean(1, keepdims=True)
    r = (ru * re).sum(1) / np.sqrt((ru ** 2).sum(1) * (re ** 2).sum(1))
    return r, ok


def stratified(U, E, ds_clip):
    out = {}
    # within-dataset: ranks normalised to percentiles inside each dataset, then pooled
    u, e, d = U.reshape(-1), E.reshape(-1), np.repeat(ds_clip, U.shape[1])
    ok = np.isfinite(u) & np.isfinite(e)
    pu, pe = np.full(u.shape, np.nan), np.full(e.shape, np.nan)
    per = {}
    for g in np.unique(d):
        m = ok & (d == g)
        pu[m], pe[m] = rankdata(u[m]) / m.sum(), rankdata(e[m]) / m.sum()
        per[g] = (int(m.sum()), float(spearmanr(u[m], e[m]).correlation))
    n = np.array([v[0] for v in per.values()]); r = np.array([v[1] for v in per.values()])
    out["within_dataset_pooled_percentile_rho"] = float(spearmanr(pu[ok], pe[ok]).correlation)
    out["within_dataset_rho_mean_weighted"] = float((n * r).sum() / n.sum())
    out["within_dataset_rho_mean_unweighted"] = float(r.mean())
    # nAUSE after removing between-dataset differences in uncertainty level
    out["within_dataset_percentile_nause"] = float(normalized_ause(pu[ok], e[ok]))
    # within clip
    rc, okc = within_clip_rho(U, E)
    out["within_clip_rho_mean"] = float(rc.mean()); out["within_clip_rho_median"] = float(np.median(rc))
    out["within_clip_n_clips"] = int(okc.sum())
    # between clip and between dataset
    cu, ce = np.nanmean(U, 1), np.nanmean(E, 1)
    okb = np.isfinite(cu) & np.isfinite(ce)
    out["between_clip_rho"] = float(spearmanr(cu[okb], ce[okb]).correlation)
    gs = np.unique(ds_clip)
    du = np.array([np.nanmean(U[ds_clip == g]) for g in gs]); de = np.array([np.nanmean(E[ds_clip == g]) for g in gs])
    out["between_dataset_rho"] = float(spearmanr(du, de).correlation)
    out["between_dataset_points"] = {g: dict(mean_unc=float(a), mpjpe_mm=float(b)) for g, a, b in zip(gs, du, de)}
    return out


def confident_bin(U, E, LM, meta, ds_clip, bo_clip, frac=0.10):
    u, e = U.reshape(-1), E.reshape(-1)
    ok = np.isfinite(u) & np.isfinite(e)
    idx = np.flatnonzero(ok)
    sel = idx[np.argsort(u[idx], kind="stable")[:int(round(frac * idx.size))]]
    clip = sel // U.shape[1]
    d_all, d_sel = np.repeat(ds_clip, U.shape[1])[idx], ds_clip[clip]
    res = dict(n_frames=int(sel.size), mean_error_mm=float(e[sel].mean()), overall_mean_error_mm=float(e[idx].mean()),
               threshold_unc=float(u[sel].max()))
    res["share_bodyonly"] = dict(in_bin=float(bo_clip[clip].mean()),
                                 overall=float(np.repeat(bo_clip, U.shape[1])[idx].mean()))
    comp = {}
    for g in np.unique(d_all):
        m_all, m_sel = d_all == g, d_sel == g
        comp[g] = dict(share_in_bin=float(m_sel.mean()), share_overall=float(m_all.mean()),
                       err_in_bin_mm=float(e[sel][m_sel].mean()) if m_sel.any() else None,
                       err_dataset_mm=float(e[idx][m_all].mean()),
                       bodyonly=bool(bo_clip[ds_clip == g][0]))
    res["by_dataset"] = dict(sorted(comp.items(), key=lambda kv: -kv[1]["share_in_bin"]))
    # error contribution: high-error frames inside the confident bin
    hi = sel[e[sel] > np.quantile(e[idx], 0.9)]
    res["n_frames_in_bin_above_global_p90_error"] = int(hi.size)
    res["datasets_of_high_error_confident_frames"] = dict(Counter(ds_clip[hi // U.shape[1]]).most_common())
    # per-landmark error in bin vs overall
    lm = LM.reshape(-1, LM.shape[-1]).astype(np.float32)
    with np.errstate(invalid="ignore"):
        lb, la = np.nanmean(lm[sel], 0), np.nanmean(lm[idx], 0)
    order = np.argsort(-np.nan_to_num(lb))
    res["landmarks_highest_error_in_bin"] = [dict(landmark=LANDMARKS[j], err_in_bin_mm=float(lb[j]),
                                                  err_overall_mm=float(la[j])) for j in order[:10]]
    # movement labels (any per-clip string field of infoData)
    keys = [k for k in meta[0] if k not in ("dataset", "subject")] if meta else []
    for k in keys:
        vals = np.array([r[k] for r in meta])
        res[f"top_{k}_in_bin"] = Counter(vals[clip]).most_common(15)
    return res


def deciles(U, E, bo_clip):
    u, e = U.reshape(-1), E.reshape(-1)
    bo = np.repeat(bo_clip, U.shape[1])
    ok = np.isfinite(u) & np.isfinite(e)
    u, e, bo = u[ok], e[ok], bo[ok]
    q = np.quantile(u, np.linspace(0, 1, 11))
    b = np.clip(np.searchsorted(q, u, side="right") - 1, 0, 9)
    return [dict(decile=i + 1, mean_error_mm=float(e[b == i].mean()), share_bodyonly=float(bo[b == i].mean()),
                 err_full_mm=float(e[(b == i) & ~bo].mean()) if ((b == i) & ~bo).any() else None,
                 err_bodyonly_mm=float(e[(b == i) & bo].mean()) if ((b == i) & bo).any() else None)
            for i in range(10)]


# --------------------------------------------------------------------------- main
def analyse(name, path, meta, ds_clip):
    a = np.load(path)
    LM = a["lm_err"]  # (N, F, 43) mm, NaN where no GT
    E = a["frame_error_mm"] if "frame_error_mm" in a else np.nanmean(LM.astype(np.float32), -1)
    U = a["unc"]
    valid = np.isfinite(LM)
    with np.errstate(invalid="ignore"):
        Uv = np.where(valid, a["lm_var"], np.nan)
        Uv = np.nanmean(Uv, -1)
    bo_clip = a["bodyonly"].reshape(len(U), -1).any(1) if a["bodyonly"].ndim > 1 else a["bodyonly"].astype(bool)
    if len(ds_clip) != len(U):
        raise RuntimeError(f"{name}: {len(U)} clips vs {len(ds_clip)} metadata rows")
    # sanity: clip type constant within dataset and equal to the known body-only datasets
    bo_ds = {g: set(bo_clip[ds_clip == g].tolist()) for g in np.unique(ds_clip)}
    assert all(len(v) == 1 for v in bo_ds.values()), f"mixed clip types inside a dataset: {bo_ds}"
    found = {g for g, v in bo_ds.items() if True in v}
    assert found == BODYONLY_EXPECTED, f"clip order mismatch? body-only datasets {found}"

    # matched definitions: error and uncertainty on the SAME landmark set
    with np.errstate(invalid="ignore"):
        E17 = np.nanmean(LM[..., EXACT17].astype(np.float32), -1)
        U17 = a["lm_var"][..., EXACT17].mean(-1)
        LM25 = LM[..., EXACT25].astype(np.float32)
        E25 = np.nanmean(LM25, -1)
        U25 = np.nanmean(np.where(np.isfinite(LM25), a["lm_var"][..., EXACT25], np.nan), -1)
    res = dict(npz=str(path))
    for tag, uu, EE in (("paper_unc", U, E), ("valid_only_unc", Uv, E),
                        ("exact17_matched", U17, E17), ("exact25_matched", U25, E25)):
        E_all = E
        E = EE
        r = dict(global_=block(uu.reshape(-1), E.reshape(-1)))
        for t, m in (("full", ~bo_clip), ("bodyonly", bo_clip)):
            r[t] = block(uu[m].reshape(-1), E[m].reshape(-1))
        r["per_dataset"] = {g: block(uu[ds_clip == g].reshape(-1), E[ds_clip == g].reshape(-1)) for g in np.unique(ds_clip)}
        r["stratified"] = stratified(uu, E, ds_clip)
        r["confident_10pct"] = confident_bin(uu, E, LM, meta, ds_clip, bo_clip)
        r["deciles"] = deciles(uu, E, bo_clip)
        res[tag] = r
        E = E_all
    return res


def fmt(x, nd=3):
    return "–" if x is None else (f"{x:.{nd}f}" if abs(x) < 1 else f"{x:.2f}")


def report(R):
    L_ = ["# TASK 2 – composition analysis\n"]
    for tag in ("paper_unc", "valid_only_unc", "exact17_matched", "exact25_matched"):
        L_.append(f"\n## Uncertainty = {tag}\n")
        L_.append("| model | ρ global | ρ full | ρ body-only | nAUSE global / full / body-only | ρ within-dataset (pooled pct) | ρ within-dataset (w. mean) | ρ within-clip (mean) | ρ between-clip | ρ between-dataset | Risk@10/25/50/75/100 |")
        L_.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for n, r in R.items():
            x = r[tag]; s = x["stratified"]; g = x["global_"]
            L_.append(f"| {n} | {fmt(g['spearman'])} | {fmt(x['full']['spearman'])} | {fmt(x['bodyonly']['spearman'])} | "
                      f"{fmt(g['nause'])} / {fmt(x['full']['nause'])} / {fmt(x['bodyonly']['nause'])} | "
                      f"{fmt(s['within_dataset_pooled_percentile_rho'])} | {fmt(s['within_dataset_rho_mean_weighted'])} | "
                      f"{fmt(s['within_clip_rho_mean'])} | {fmt(s['between_clip_rho'])} | {fmt(s['between_dataset_rho'])} | "
                      + " / ".join(fmt(g["risk_at_coverage_mm"][c]) for c in ("10", "25", "50", "75", "100")) + " |")
        for n, r in R.items():
            x = r[tag]
            L_.append(f"\n### {n} – per dataset ({tag})\n")
            L_.append("| dataset | body-only | n frames | MPJPE | mean unc | ρ | nAUSE | Risk@10 | share of 10% most confident |")
            L_.append("|---|---|---|---|---|---|---|---|---|")
            cb = x["confident_10pct"]["by_dataset"]
            for g, b in x["per_dataset"].items():
                L_.append(f"| {g} | {cb[g]['bodyonly']} | {b['n']} | {fmt(b['mpjpe_mm'])} | {b.get('mean_unc', float('nan')):.3g} | "
                          f"{fmt(b.get('spearman'))} | {fmt(b.get('nause'))} | {fmt(b.get('risk_at_coverage_mm', {}).get('10'))} | "
                          f"{cb[g]['share_in_bin']:.3f} (overall {cb[g]['share_overall']:.3f}) |")
            c = x["confident_10pct"]
            L_.append(f"\n10% most confident: error {c['mean_error_mm']:.2f} mm (overall {c['overall_mean_error_mm']:.2f}); "
                      f"body-only share {c['share_bodyonly']['in_bin']:.3f} (overall {c['share_bodyonly']['overall']:.3f}); "
                      f"frames above global p90 error: {c['n_frames_in_bin_above_global_p90_error']} "
                      f"{c['datasets_of_high_error_confident_frames']}")
            L_.append("Highest-error landmarks in the bin: " + ", ".join(
                f"{d['landmark']} {d['err_in_bin_mm']:.1f} ({d['err_overall_mm']:.1f})" for d in c["landmarks_highest_error_in_bin"]))
            for k in c:
                if k.startswith("top_"):
                    L_.append(f"{k}: {c[k][:10]}")
            L_.append("Error by uncertainty decile (all / full / body-only, body-only share): " + "; ".join(
                f"D{d['decile']} {d['mean_error_mm']:.1f}/{fmt(d['err_full_mm'])}/{fmt(d['err_bodyonly_mm'])} ({d['share_bodyonly']:.2f})"
                for d in x["deciles"]))
    return "\n".join(L_) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help="name=path/to/framewise.npz")
    ap.add_argument("--data-root", default=ENHANCER_DATA_DIR)
    ap.add_argument("--split-file", default=None, help="default: lib.paths.split_file(data_root)")
    ap.add_argument("--out", default="outputs/revision2_composition")
    args = ap.parse_args()
    args.split_file = args.split_file or default_split_file(args.data_root)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    meta, keys = clip_metadata(Path(args.data_root), Path(args.split_file))
    json.dump(keys, open(out / "infoData_keys.json", "w"), indent=1)
    ds_clip = np.array([r["dataset"] for r in meta])
    R = {}
    for spec in args.models:
        name, path = spec.split("=", 1)
        print(f"[{name}] {path}", flush=True)
        R[name] = analyse(name, ROOT / path, meta, ds_clip)
    json.dump(R, open(out / "composition.json", "w"), indent=1)
    md = report(R)
    (out / "composition.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
