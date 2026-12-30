"""Body poses on the 60 Hz video grid (extended by the largest lag on both sides): the joint coordinates of the released mocap IK are interpolated linearly
(angles unwrapped) and then forward kinematics is applied, so that every segment stays rigid. opensim env. Output: cache/poses60/<subject>.npz"""
import glob, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from body_poses import BODIES, DATA, ROOT
OUT = os.path.join(ROOT, "outputs/oracle_keypoints/cache"); TAG = sys.argv[1] if len(sys.argv) > 1 else ""   # TAG "_OP": time grid of OpenPose_highAccuracy


def one(s):
    import opensim as osim
    osim.Logger.setLevelString("Off"); G = json.load(open(OUT + f"/video_grid{TAG}.json")); base = os.path.join(DATA, s, "OpenSimData/Mocap")
    model = osim.Model(glob.glob(base + "/Model/*scaled.osim")[0]); st = model.initSystem(); cs, bs = model.getCoordinateSet(), model.getBodySet(); out = {}; wraps = 0
    for key, (t0, n) in G.items():
        if key.split("/")[0] != s: continue
        tr = key.split("/")[1]; lines = open(f"{base}/IK/{tr}.mot").read().splitlines(); h = next(i for i, l in enumerate(lines) if l.strip() == "endheader")
        cols = lines[h + 1].split(); A = np.array([l.split() for l in lines[h + 2:] if l.strip()], float); A = A[np.r_[True, np.diff(A[:, 0]) > 0]]
        co = [cs.get(c) for c in cols[1:]]; rot = [c.getMotionType() == 1 or c.getName() in ("knee_angle_r_beta", "knee_angle_l_beta") for c in co]
        Q = np.stack([np.unwrap(np.radians(A[:, j + 1])) if r else A[:, j + 1] for j, r in enumerate(rot)], 1)
        wraps += int(sum((np.abs(np.diff(np.radians(A[:, j + 1]))) > np.pi).sum() for j, r in enumerate(rot) if r))
        t = t0 + np.arange(-20, n + 20) / 60; t = t[(t >= A[0, 0] - 1e-6) & (t <= A[-1, 0] + 1e-6)]
        q = np.stack([np.interp(t, A[:, 0], Q[:, j]) for j in range(Q.shape[1])], 1); R, P = np.empty((len(t), len(BODIES), 3, 3)), np.empty((len(t), len(BODIES), 3))
        for i, row in enumerate(q):
            for c, v in zip(co, row): c.setValue(st, float(v), False)
            model.realizePosition(st)
            for k, b in enumerate(BODIES):
                T = bs.get(b).getTransformInGround(st); Rm, p = T.R(), T.p()
                P[i, k] = [p.get(a) for a in range(3)]; R[i, k] = [[Rm.get(a, c) for c in range(3)] for a in range(3)]
        out.update({tr + "/time": t, tr + "/R": R, tr + "/t": P})
    os.makedirs(OUT + "/poses60" + TAG, exist_ok=True); np.savez(f"{OUT}/poses60{TAG}/{s}.npz", **out); return s, len(out) // 3, wraps


if __name__ == "__main__":
    with ProcessPoolExecutor(10) as ex:
        for r in ex.map(one, sorted(s for s in os.listdir(DATA) if s.startswith("subject"))): print(*r, flush=True)
