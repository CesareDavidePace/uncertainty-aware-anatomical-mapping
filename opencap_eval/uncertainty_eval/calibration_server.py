"""Part IV. Calibration of the ensemble variance (raw, and scale estimated on the other participants), HRNet 2 cameras, series A B C, W and S, recomputed on the server from cache/pred9 with the unchanged calib(). Output: calibration_server.json"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from configs9 import C, MAIN, ROOT
import numpy as np
import opencap_eval.calibration as cal
z = np.load(f"{C}/pred9/{MAIN}.npz"); cal.LOWER_EXACT_IDX = list(range(17)); o, mx = {}, 0
for m in "WS":
    subj = np.array([k.split("/")[0] for k in z[m + "/key"]]); g = z[m + "/gt"]; det = z[m + "/det"].astype(np.float64)
    for s, i in dict(A=0, B=5, C=10).items():
        p = det[i:i + 5]; r = o[f"{s}_{m}"] = cal.calib(p.mean(0).astype(np.float32), p.var(0).astype(np.float32), g, subj); old = json.load(open(f"{ROOT}/outputs/uncertainty_eval/checks/{s}_{m}/calibration.json"))["ensemble"]
        d = max(abs(r[v][q] - old[v][q]) for v in r for q in r[v] if isinstance(r[v][q], float)); mx = max(mx, d); print(s, m, {v: round(r[v]["coverage@95"], 4) for v in ("raw", "scale_only_loso")}, "max difference from the stored file", d)
json.dump(dict(max_abs_difference_from_other_machine=mx, series=o), open(ROOT + "/outputs/uncertainty_eval/calibration_server.json", "w"), indent=1)
