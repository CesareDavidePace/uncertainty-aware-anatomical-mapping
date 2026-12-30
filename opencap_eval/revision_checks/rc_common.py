"""Shared statistics of the revision checks. Metric definitions are those of qc_baselines.evaluate / boot_delta; here they are
written with frame weights so that 2,000 participant resamples are fast (test_metrics() checks them against the originals,
on the full data and on real resamples). Bootstrap: 10 participants drawn with replacement, seed 20260727, the same
resamples for every signal. Reported: point estimate on the full data and 95% percentile interval."""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
from scipy.stats import rankdata

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, ROOT)
from opencap_eval.qc_baselines import evaluate, loso_labels, pct_rank  # noqa: E402,F401

OUT = os.path.join(ROOT, "outputs/revision_checks")
SEEDS = (42, 43, 44, 45, 46, 47)
MC = [f"mc{s}" for s in SEEDS]
B, SEED = 2000, 20260727
SUBJ = np.unique([f"subject{i}" for i in range(2, 12)])
_rng = np.random.default_rng(SEED)
W = np.stack([np.bincount(_rng.choice(len(SUBJ), len(SUBJ)), minlength=len(SUBJ)) for _ in range(B)]).astype(float)
W1 = np.vstack([np.ones(len(SUBJ)), W])  # row 0 = full data
ALPHA = np.linspace(0, 0.99, 100)
_D = None


def base():
    global _D
    if _D is None:
        z = np.load(os.path.join(OUT, "cache/base.npz"))
        _D = {k: z[k] for k in z.files}
        _D["si"] = np.searchsorted(SUBJ, _D["subject"])
        assert (SUBJ[_D["si"]] == _D["subject"]).all()
    return _D


# ---------------------------------------------------------------- per-group quantities
def group_apply(f, g, *arrays, min_n=1):
    """{group: f(*arrays restricted to the group)}; NaN under min_n frames."""
    names, inv = np.unique(g, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    cut = np.r_[0, np.cumsum(np.bincount(inv))]
    v = [f(*(a[order[a0:a1]] for a in arrays)) if a1 - a0 >= min_n else np.nan for a0, a1 in zip(cut[:-1], cut[1:])]
    return names, np.array(v, float)


def spearman(u, e):
    if np.ptp(u) == 0 or np.ptp(e) == 0:
        return np.nan
    return float(np.corrcoef(rankdata(u), rankdata(e))[0, 1])


def rho_groups(u, e, g, min_n=30):
    return group_apply(spearman, g, u, e, min_n=min_n)


def subj_of(names):
    """participant index of 'subjectX/trial' group names"""
    return np.searchsorted(SUBJ, [n.split("/")[0] for n in names])


def boot_mean(v, si):
    """(point, B values) of the mean of per-group values v, groups nested in participants si."""
    ok = np.isfinite(v)
    S, N = np.bincount(si[ok], v[ok], len(SUBJ)), np.bincount(si[ok], minlength=len(SUBJ))
    r = (W1 @ S) / np.maximum(W1 @ N, 1e-12)
    r[(W1 @ N) == 0] = np.nan
    return r


def summ(r, n=None):
    """r: vector whose element 0 is the point estimate and the rest the bootstrap values."""
    lo, hi = np.nanpercentile(r[1:], [2.5, 97.5])
    d = dict(estimate=float(r[0]), ci_95=[float(lo), float(hi)])
    if n is not None:
        d["n"] = int(n)
    return d


def sdiff(a, b):
    d = summ(a - b)
    d["ci_excludes_0"] = bool(d["ci_95"][0] > 0 or d["ci_95"][1] < 0)
    d["bootstrap_median"] = float(np.nanmedian((a - b)[1:]))
    return d


def seeds_summary(point):
    v = np.array(point, float)
    return dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), per_seed={str(s): float(x) for s, x in zip(SEEDS, v)})


# ---------------------------------------------------------------- pooled metrics with frame weights
def pooled(u, e, si, y=None, covs=(0.75, 0.5), rows=None, only_risk=False):
    """dict metric -> vector (full data, resamples): rho, nause, risk@c, auroc_p90, ap_p90; frames weighted by participant."""
    ok = np.isfinite(u) & np.isfinite(e)
    u, e, si = u[ok], e[ok], si[ok]
    y = None if y is None else y[ok]
    WW = W1 if rows is None else rows
    ou, oe = np.argsort(u, kind="stable"), np.argsort(e, kind="stable")
    n = len(u)
    # groups of ties, for midranks
    gu, ge = (np.cumsum(np.r_[0, np.diff(x[o]) != 0]) for x, o in ((u, ou), (e, oe)))
    R = {k: np.empty(len(WW)) for k in ["rho", "nause", "risk@100"] + [f"risk@{int(c * 100)}" for c in covs] + (["auroc_p90", "ap_p90"] if y is not None else [])}

    def midrank(o, g, w):
        t = np.bincount(g, w[o])
        c = np.cumsum(t)
        r = np.empty(n)
        r[o] = (c - (t - 1) / 2)[g]
        return r

    def keep_curve(cw, ce, N):  # mean of the kept frames after removing the worst round(alpha N)
        k = N - np.minimum(N - 1, np.round(ALPHA * N))
        return np.interp(k, cw, ce) / k
    eu, ee, su, se = e[ou], e[oe], si[ou], si[oe]
    for b, ws in enumerate(WW):
        w = ws[si]
        N = w.sum()
        if only_risk:
            cw, ce = np.r_[0, np.cumsum(ws[su])], np.r_[0, np.cumsum(ws[su] * eu)]
            R["risk@100"][b] = ce[-1] / N
            for c in covs:
                k = max(1, int(round(c * N)))
                R[f"risk@{int(c * 100)}"][b] = np.interp(k, cw, ce) / k
            continue
        ru, re = midrank(ou, gu, w), midrank(oe, ge, w)
        m = (N + 1) / 2
        du, de = ru - m, re - m
        R["rho"][b] = (w * du * de).sum() / np.sqrt((w * du * du).sum() * (w * de * de).sum())
        cw, ce = np.r_[0, np.cumsum(ws[su])], np.r_[0, np.cumsum(ws[su] * eu)]
        co, cq = np.r_[0, np.cumsum(ws[se])], np.r_[0, np.cumsum(ws[se] * ee)]
        mean = ce[-1] / N
        mod, orc = keep_curve(cw, ce, N) / mean, keep_curve(co, cq, N) / mean
        R["nause"][b] = np.trapz(mod - orc, ALPHA) / np.trapz(1 - orc, ALPHA)
        R["risk@100"][b] = mean
        for c in covs:
            k = max(1, int(round(c * N)))
            R[f"risk@{int(c * 100)}"][b] = np.interp(k, cw, ce) / k
        if y is not None:
            wp, wn = ws[su] * y[ou], ws[su] * ~y[ou]
            tp, fp = np.bincount(gu, wp)[::-1], np.bincount(gu, wn)[::-1]
            TP, FP = np.cumsum(tp), np.cumsum(fp)
            P, Q = TP[-1], FP[-1]
            if P == 0 or Q == 0:
                R["auroc_p90"][b] = R["ap_p90"][b] = np.nan
                continue
            R["ap_p90"][b] = (tp / P * TP / np.maximum(TP + FP, 1e-12)).sum()
            R["auroc_p90"][b] = (fp * (TP - tp / 2)).sum() / (P * Q)
    return R


def full_metrics(u, e, key, si, y, covs=(0.75, 0.5)):
    """pooled metrics + rho_trial, all as (point, resamples) vectors"""
    R = pooled(u, e, si, y, covs)
    ok = np.isfinite(u) & np.isfinite(e)
    names, r = rho_groups(u[ok], e[ok], key[ok])
    R["rho_trial"] = boot_mean(r, subj_of(names))
    return R


def _job(a):
    f, args = a
    return f(*args)


def pmap(f, jobs, workers=int(os.environ.get("RC_WORKERS", 14))):
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(_job, [(f, j) for j in jobs]))


def save(obj, name):
    obj = dict(meta=dict(n_boot=B, seed=SEED, interval="95% percentile, participant-cluster bootstrap (10 participants), paired resamples",
                         config="HRNet, 2 cameras, published networks (MC seeds 42-47; ensemble 43-47)"), **obj)
    json.dump(obj, open(os.path.join(OUT, name), "w"), indent=1)
    print("written", name)


def test_metrics():
    """weighted versions against qc_baselines.evaluate, on the full data and on three real resamples"""
    D = base()
    m = D["F"] & np.isfinite(D["eh_en"]) & np.isfinite(D["ik_hyb_en"])
    e, si, key, sb = D["eh_en"][m], D["si"][m], D["key"][m], D["subject"][m]
    y = loso_labels(e, sb)
    worst = 0.0
    for u in (D["u_en"][m], D["ik_hyb_en"][m]):
        for row in (0, 1, 2, 3):
            R = pooled(u, e, si, y, rows=W1[[row]])
            sel = np.concatenate([np.repeat(np.flatnonzero(si == s), int(W1[row, s])) for s in range(len(SUBJ))])
            ref = evaluate(u[sel], e[sel], key[sel], y[sel])
            for k in ("rho", "nause", "risk@75", "risk@50", "auroc_p90", "ap_p90"):
                worst = max(worst, abs(R[k][0] - ref[k]) / (100 if "risk" in k else 1))
    return worst
