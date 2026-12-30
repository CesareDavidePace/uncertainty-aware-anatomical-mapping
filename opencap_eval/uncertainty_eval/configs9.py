"""Part III, inputs for the nine detector / camera configurations (run on the server).
configs9.py grid            time grids of the configurations -> outputs/oracle_keypoints/cache/video_grid<TAG>.json (then body_poses60.py TAG, opensim env)
configs9.py pred CONFIG...  members (43-57) and MC dropout (43-57, 50 samples) on the whole trials, W (warm-up, K = 19) and S (original windows): same functions as video_inference.py -> cache/pred9/<CONFIG>.npz
CONFIG = detector__cameras. TAG is empty for HRNet__2-cameras. Environment: LABVALIDATION_DIR, UAM_CKPT_DIR=checkpoints."""
import json, os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_v, "1")
from concurrent.futures import ProcessPoolExecutor
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")); sys.path[:0] = [ROOT, ROOT + "/results/revision/scripts"]
CONFIGS = [f"{d}__{c}-cameras" for d in ("HRNet", "OpenPose_highAccuracy", "OpenPose_default") for c in (2, 3, 5)]; MAIN = "HRNet__2-cameras"; tag = lambda c: "" if c == MAIN else "_" + c
C = ROOT + "/outputs/uncertainty_eval/cache"; SEEDS = list(range(43, 58)); K0 = 19


def windows(c):
    from opencap_eval.common import DATA_ROOT_DEFAULT
    from opencap_eval.run_inference import build_windows
    r = build_windows(DATA_ROOT_DEFAULT, *c.split("__")); return r[1], r[2], dict(build_windows.last_flagged)


def grid(c):
    m, per, fl = windows(c); d = ROOT + "/outputs/oracle_keypoints/cache"; os.makedirs(d, exist_ok=True); json.dump({"/".join(k): [float(q["t"][0]), len(q["t"])] for k, q in per.items()}, open(f"{d}/video_grid{tag(c)}.json", "w")); return c, len(per), sum(len(q["t"]) for q in per.values()), fl


def pred(c, workers):
    from video_inference import frame_rows, predict
    os.makedirs(C + "/pred9", exist_ok=True); meta, per, fl = windows(c); o, todo, rows = dict(flagged=json.dumps(fl)), [], {}
    for mode, sch, k in (("W", "overlap", K0), ("S", "standard", 0)):
        jobs, r = frame_rows(meta, per, k, sch); X = np.stack([per[s, t]["kp_c"][a:a + 60] for s, t, a in jobs]).astype(np.float32); rows[mode] = r; todo += [(mode, (kind, s, X, 50 if kind == "mc" else 0)) for s in SEEDS for kind in ("det", "mc")]
    with ProcessPoolExecutor(workers) as ex: R = dict(zip([(m, j[0], j[1]) for m, j in todo], ex.map(predict, [j for _, j in todo])))
    from opencap_eval.common import LOWER_EXACT_IDX as L
    for mode, r in rows.items():
        w, p, s, t, f, _, _ = (np.array(x) for x in zip(*r)); g = np.stack([per[a, b]["gt_c"][i] for a, b, i in zip(s, t, f)])[:, L].astype(np.float32); o.update({mode + "/key": np.char.add(np.char.add(s, "/"), t), mode + "/frame": f, mode + "/time": np.array([per[a, b]["t"][i] for a, b, i in zip(s, t, f)]), mode + "/gt": g})
        o[mode + "/det"] = np.stack([R[mode, "det", q][w, p][:, L] for q in SEEDS]); o[mode + "/mc_mu"], o[mode + "/mc_u"] = np.stack([R[mode, "mc", q][0][w, p][:, L] for q in SEEDS]), np.stack([R[mode, "mc", q][1][w, p][:, L].mean((1, 2)) for q in SEEDS])
    np.savez(f"{C}/pred9/{c}.npz", **o); return c, {m: len(r) for m, r in rows.items()}, fl


if __name__ == "__main__":
    if sys.argv[1] == "grid":
        with ProcessPoolExecutor(9) as ex: [print(*r, flush=True) for r in ex.map(grid, CONFIGS)]
    else:
        for c in sys.argv[2:] or CONFIGS: print(*pred(c, int(os.environ.get("W", 12))), flush=True)
