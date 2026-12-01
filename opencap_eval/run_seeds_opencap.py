"""OpenCap evaluation of several LSTM MC-dropout seeds (and optionally a deep
ensemble) on all 9 detector/camera configurations, the augmenter QC with the
Phase-1 protocol and with the Uhlrich protocol, and mean ± SD over seeds.

Usage:
  python opencap_eval/run_seeds_opencap.py [--configs all|primary] [--ens name=ck1,ck2,...] \
      s42=path/to.ckpt s43=... s44=...
Outputs in outputs/opencap_seeds/: per-run npz + metrics_*.json, uhlrich_qc_*.json,
opencap_seeds_summary.json, opencap_seeds_table.md.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs/opencap_seeds")
DETS = ["HRNet", "OpenPose_highAccuracy", "OpenPose_default"]
CAMS = ["2-cameras", "3-cameras", "5-cameras"]
PRIMARY = ("HRNet", "2-cameras")
COV = ("10", "25", "50", "75", "100")


def sh(cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def extract(m, uq=None):
    """Scalar metrics of one MC/ensemble block of metrics.py (+ Uhlrich QC block)."""
    x = {"mpjpe_mm": m["mpjpe_mm"], "spearman": m["spearman"], "nause": m["nause"]}
    for c in COV:
        x[f"risk@{c}"] = m["risk_at_coverage_mm"][c]
    for q in ("0.5", "1", "2", "5"):
        x[f"pr_auc@q{q}"] = m["matched_quantile"][q]["pr_auc"]
        x[f"roc_auc@q{q}"] = m["matched_quantile"][q]["roc_auc"]
    t = m["triage_of_augmenter"]
    x["qc_aug.spearman"], x["qc_aug.nause"] = t["spearman"], t["nause"]
    for c in COV:
        x[f"qc_aug.risk@{c}"] = t["risk_at_coverage_mm"][c]
    a = m["angle_proxy_deg"]
    x["angle_ankle_deg"] = a["all"]
    for c in ("10", "50"):
        x[f"angle_ankle@{c}"] = a["at_coverage"][c]
    x["walking.spearman"] = m["per_activity"]["walking"]["spearman"]
    x["walking.nause"] = m["per_activity"]["walking"]["nause"]
    x["subject3.nause"] = m["per_subject"]["subject3"]["nause"]
    x["between_subject_rho"] = m["between_subject_spearman_of_means"]
    if "matched17" in m:
        q = m["matched17"]
        x["m17.mpjpe_mm"], x["m17.spearman"], x["m17.nause"] = q["mpjpe_mm"], q["spearman"], q["nause"]
        for c in COV:
            x[f"m17.risk@{c}"] = q["risk_at_coverage_mm"][c]
        x["m17.qc_aug.mpjpe_mm"] = q["triage_of_augmenter"]["mpjpe_mm"]
        x["m17.qc_aug.spearman"], x["m17.qc_aug.nause"] = q["triage_of_augmenter"]["spearman"], q["triage_of_augmenter"]["nause"]
        for c in COV:
            x[f"m17.qc_aug.risk@{c}"] = q["triage_of_augmenter"]["risk_at_coverage_mm"][c]
        for c in ("10", "50"):
            x[f"m17.angle_ankle@{c}"] = q["angle_proxy_deg_at_coverage"][c]
        x["m17.walking.spearman"] = q["per_activity"]["walking"]["spearman"]
        x["m17.walking.nause"] = q["per_activity"]["walking"]["nause"]
        x["m17.subject3.nause"] = q["per_subject"]["subject3"]["nause"]
        x["m17.between_subject_rho"] = q["between_subject_spearman_of_means"]
    if uq is not None:
        for setname in ("lat17", "lat17_arms25"):
            r = uq[setname]
            x[f"uhlrich_{setname}.model_mm"] = r["protocol_error_mm_mean_over_trials"][uq["_tag"]]
            x[f"uhlrich_{setname}.augmenter_mm"] = r["protocol_error_mm_mean_over_trials"]["aug_released"]
            q = r[f"qc_augmenter_by_{uq['_tag']}_uncertainty"]
            x[f"uhlrich_{setname}.qc_aug.spearman"] = q["spearman"]
            x[f"uhlrich_{setname}.qc_aug.nause"] = q["nause"]
            for c in COV:
                x[f"uhlrich_{setname}.qc_aug.risk@{c}"] = q["risk_at_coverage_mm"][c]
            q = r.get(f"qc_augmenter_by_{uq['_tag']}_uncertainty_matched")
            if q is not None:
                x[f"uhlrich_{setname}.qc_aug_matched.spearman"] = q["spearman"]
                x[f"uhlrich_{setname}.qc_aug_matched.nause"] = q["nause"]
                for c in COV:
                    x[f"uhlrich_{setname}.qc_aug_matched.risk@{c}"] = q["risk_at_coverage_mm"][c]
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help="name=ckpt (MC dropout)")
    ap.add_argument("--configs", default="all", choices=["all", "primary"])
    ap.add_argument("--ens", default=None, help="name=ckpt1,ckpt2,... deep ensemble (evaluated with the first MC model)")
    ap.add_argument("--py", default=sys.executable)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    models = dict(s.split("=", 1) for s in args.models)
    ens_name, ens_ckpts = (args.ens.split("=", 1)[0], args.ens.split("=", 1)[1].split(",")) if args.ens else (None, None)
    cfgs = [(d, c) for d in DETS for c in CAMS] if args.configs == "all" else [PRIMARY]

    rows = {}  # (cfg, name) -> scalars
    for det, cam in cfgs:
        cfg = f"{det}__{cam}"
        for i, (name, ck) in enumerate(models.items()):
            npz = os.path.join(OUT, f"{name}__{cfg}.npz")
            with_ens = ens_name is not None and i == 0
            if not os.path.exists(npz):
                cmd = [args.py, "opencap_eval/run_inference.py", "--detector", det, "--cams", cam, "--mc-ckpt", ck, "--out", npz]
                cmd += ["--ens-ckpts", *ens_ckpts] if with_ens else ["--no-ensemble"]
                sh(cmd)
            mj = os.path.join(OUT, f"metrics_{name}__{cfg}.json")
            if not os.path.exists(mj):
                sh([args.py, "opencap_eval/metrics.py", npz, "--out-dir", OUT])
            uj = os.path.join(OUT, f"uhlrich_qc_{name}__{cfg}.json")
            if not os.path.exists(uj):
                sh([args.py, "opencap_eval/uhlrich_qc.py", uj, npz])
            M = json.load(open(mj))
            U = list(json.load(open(uj)).values())[0]
            rows[(cfg, name)] = extract(M["mc"], dict(U, _tag="mc"))
            rows[(cfg, "augmenter")] = {"mpjpe_mm": M["augmenter"]["mpjpe_mm"], "angle_ankle_deg": M["augmenter"]["angle_proxy_deg"]}
            if with_ens:
                rows[(cfg, ens_name)] = extract(M["en"], dict(U, _tag="en"))

    # ---- aggregate over MC seeds -------------------------------------------------
    names = list(models)
    summary = {}
    for det, cam in cfgs:
        cfg = f"{det}__{cam}"
        keys = list(rows[(cfg, names[0])])
        agg = {}
        for k in keys:
            v = np.array([rows[(cfg, n)][k] for n in names], float)
            agg[k] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                          min=float(v.min()), max=float(v.max()), per_seed=dict(zip(names, v.tolist())))
        summary[cfg] = dict(mc_seeds=agg, augmenter=rows[(cfg, "augmenter")],
                            ensemble=rows.get((cfg, ens_name)) if ens_name else None)
    # subject-cluster bootstrap CIs per seed, primary configuration
    boot = {}
    for n in names:
        p = os.path.join(OUT, f"metrics_{n}__{PRIMARY[0]}__{PRIMARY[1]}.json")
        if os.path.exists(p):
            B = json.load(open(p))["bootstrap"]
            boot[n] = dict(marginal=B["marginal"].get("mc"),
                           paired_vs_augmenter=B["paired"].get("mc-augmenter:mpjpe_mm"),
                           marginal_matched17=B["marginal"].get("mc_matched17"),
                           paired_vs_augmenter_matched17=B["paired"].get("mc_matched17-augmenter_matched17:mpjpe_mm"))
    json.dump(dict(models=models, ensemble=dict(name=ens_name, ckpts=ens_ckpts), summary=summary, bootstrap_primary=boot),
              open(os.path.join(OUT, "opencap_seeds_summary.json"), "w"), indent=1)

    # ---- markdown -------------------------------------------------------------------
    f2 = lambda a: (("%.3f ± %.3f" if abs(a["mean"]) < 1 else "%.2f ± %.2f") % (a["mean"], a["sd"]))
    L = [f"# OpenCap, LSTM MC dropout canonical seeds ({', '.join(names)}): mean ± SD\n"]
    pc = f"{PRIMARY[0]}__{PRIMARY[1]}"
    if pc in summary:
        L.append(f"## Primary configuration {pc}\n")
        L.append("| metric | " + " | ".join(["mean ± SD"] + names + ([ens_name] if ens_name else [])) + " |")
        L.append("|---|" + "---|" * (1 + len(names) + (1 if ens_name else 0)))
        S = summary[pc]
        for k, a in S["mc_seeds"].items():
            f = "%.3f" if abs(a["mean"]) < 1 else "%.2f"
            ens_v = S["ensemble"].get(k) if S["ensemble"] else None
            L.append(f"| {k} | {f2(a)} | " + " | ".join(f % a["per_seed"][n] for n in names)
                     + (f" | {f % ens_v}" if ens_name and ens_v is not None else "") + " |")
        L.append(f"\nAugmenter: MPJPE {S['augmenter']['mpjpe_mm']:.2f} mm, ankle angle {S['augmenter']['angle_ankle_deg']:.2f} deg")
        for n, b in boot.items():
            m = b["marginal"]
            L.append(f"- {n}: rho {m['spearman']['median']:.3f} [{m['spearman']['ci_95'][0]:.3f}, {m['spearman']['ci_95'][1]:.3f}], "
                     f"nAUSE {m['nause']['median']:.3f} [{m['nause']['ci_95'][0]:.3f}, {m['nause']['ci_95'][1]:.3f}], "
                     f"MC - augmenter MPJPE {b['paired_vs_augmenter']['median']:.2f} "
                     f"[{b['paired_vs_augmenter']['ci_95'][0]:.2f}, {b['paired_vs_augmenter']['ci_95'][1]:.2f}]")
    if len(cfgs) > 1:
        L.append("\n## All configurations (mean ± SD over seeds)\n")
        cols = ["mpjpe_mm", "spearman", "nause", "risk@10", "risk@50", "risk@75", "qc_aug.spearman", "qc_aug.nause",
                "uhlrich_lat17.model_mm", "uhlrich_lat17.augmenter_mm", "uhlrich_lat17.qc_aug.spearman", "uhlrich_lat17.qc_aug.nause",
                "m17.spearman", "m17.nause", "m17.risk@10", "m17.qc_aug.spearman", "uhlrich_lat17.qc_aug_matched.spearman"]
        L.append("| config | augmenter MPJPE | " + " | ".join(cols) + " |")
        L.append("|---|---|" + "---|" * len(cols))
        for cfg, S in summary.items():
            L.append(f"| {cfg} | {S['augmenter']['mpjpe_mm']:.2f} | " + " | ".join(f2(S["mc_seeds"][c]) for c in cols) + " |")
        L.append("\nRange over the 9 configurations of the seed means: " + "; ".join(
            f"{c} {min(S['mc_seeds'][c]['mean'] for S in summary.values()):.3f}–{max(S['mc_seeds'][c]['mean'] for S in summary.values()):.3f}"
            for c in ("spearman", "nause", "qc_aug.spearman", "uhlrich_lat17.qc_aug.spearman", "m17.spearman", "m17.nause")))
    open(os.path.join(OUT, "opencap_seeds_table.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
