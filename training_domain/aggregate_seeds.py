"""Mean ± SD (ddof=1) over the seed runs of recompute_amass.py output.
Usage: python training_domain/aggregate_seeds.py outputs/revision2_seeds [name_regex] [file_prefix]
(defaults: lstm_mc_canon_s\d+ , seeds) -> <prefix>_summary.json, <prefix>_table.md
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

d = Path(sys.argv[1])
S = json.load(open(d / "summary.json"))
B = json.load(open(d / "bootstrap.json")) if (d / "bootstrap.json").exists() else None
PAT = sys.argv[2] if len(sys.argv) > 2 else r"lstm_mc_canon_s\d+"
PREFIX = sys.argv[3] if len(sys.argv) > 3 else "seeds"
seeds = sorted([k for k in S if re.fullmatch(PAT, k)])
assert len(seeds) >= 2, f"need >=2 seed runs, found {seeds}"

COV = ("10", "25", "50", "75", "100")
Q = ("0.5", "1", "2", "5")


def extract(m):
    out = {}
    for sub in ("all_landmarks", "exact25", "exact17_lower"):
        x = m[sub]
        out[f"{sub}.mpjpe_mm"] = x["mpjpe_mm"]
        out[f"{sub}.spearman"] = x["spearman"]
        out[f"{sub}.nause"] = x["nause"]
        for c in COV:
            out[f"{sub}.risk@{c}"] = x["risk_at_coverage_mm"][c]
        for q in Q:
            out[f"{sub}.pr_auc@q{q}"] = x["matched_quantile"][q]["pr_auc"]
            out[f"{sub}.roc_auc@q{q}"] = x["matched_quantile"][q]["roc_auc"]
    a = m["angle_proxy"]
    for k in ("mean_all_deg", "mean_knee_deg", "mean_ankle_deg"):
        out[f"angle.{k}"] = a[k]
    for c in COV:
        t = a["downstream_table"][c]
        out[f"angle.all@{c}"] = t["angle_all_deg"]
        out[f"angle.knee@{c}"] = t["angle_knee_deg"]
        out[f"angle.ankle@{c}"] = t["angle_ankle_deg"]
        out[f"angle.random_all@{c}"] = t["random_angle_all_deg"]
    p = m["per_landmark"]
    out["per_landmark.max_over_min_error"] = p["max_over_min_error"]
    out["per_landmark.median_spearman"] = p["median_spearman"]
    return out


vals = {s: extract(S[s]["metrics"]) for s in seeds}
keys = list(vals[seeds[0]])
agg = {}
for k in keys:
    v = np.array([vals[s][k] for s in seeds], float)
    agg[k] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), min=float(v.min()), max=float(v.max()),
                  per_seed={s: float(vals[s][k]) for s in seeds})
refs = {r: extract(S[r]["metrics"]) for r in ("lstm_mc", "ablation_prior_fixed", "deep_ensemble", "deep_ensemble_canon") if r in S}
json.dump(dict(seeds=seeds, ckpts={s: S[s]["spec"]["ckpts"] for s in seeds}, aggregate=agg, references=refs),
          open(d / f"{PREFIX}_summary.json", "w"), indent=1)

L = [f"# {PREFIX}: {len(seeds)} runs matching {PAT} ({', '.join(seeds)})\n",
     "mean ± SD (ddof=1) [min–max]; reference columns = single runs\n"]
ref_names = list(refs)
L.append("| metric | " + " | ".join(["seeds"] + ref_names) + " |")
L.append("|---|" + "---|" * (1 + len(ref_names)))
for k in keys:
    a = agg[k]
    f = "%.3f" if abs(a["mean"]) < 1 else "%.2f"
    row = (f % a["mean"]) + " ± " + (f % a["sd"]) + " [" + (f % a["min"]) + "–" + (f % a["max"]) + "]"
    L.append(f"| {k} | {row} | " + " | ".join(f % refs[r][k] for r in ref_names) + " |")
if B:
    L.append("\n## Subject-cluster bootstrap per seed (all landmarks), median [95% CI]\n")
    for s in seeds + ref_names:
        if s in B["marginal"]:
            m = B["marginal"][s]["all_landmarks"]
            L.append(f"- {s}: " + ", ".join(f"{n} {v['median']:.3f} [{v['ci_95'][0]:.3f}, {v['ci_95'][1]:.3f}]" for n, v in m.items()))
(d / f"{PREFIX}_table.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
