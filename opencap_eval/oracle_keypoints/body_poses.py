"""Poses of the bodies of the scaled mocap model along the released mocap IK of LabValidation (100 Hz), scale factors of the bodies, and
positions of the model's own experimental markers (for a check against the released IK marker errors).
Run with the opensim env: ~/anaconda3/envs/opensim/bin/python opencap_eval/oracle_keypoints/body_poses.py
Output: outputs/oracle_keypoints/cache/poses/<subject>.npz"""
import glob, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, ROOT)
from lib.paths import LABVALIDATION_DIR as DATA  # noqa: E402
BODIES = ["pelvis", "torso"] + [b + s for s in ("_r", "_l") for b in ("femur", "tibia", "calcn", "humerus", "radius")]


def one(subj):
    import opensim as osim
    osim.Logger.setLevelString("Off")
    base = os.path.join(DATA, subj, "OpenSimData", "Mocap")
    model = osim.Model(glob.glob(base + "/Model/*scaled.osim")[0]); generic = osim.Model(glob.glob(base + "/Model/*generic.osim")[0])
    st = model.initSystem(); generic.initSystem()
    cs, bs = model.getCoordinateSet(), model.getBodySet()
    scale = np.array([[bs.get(b).get_attached_geometry(0).get_scale_factors().get(i) for i in range(3)] for b in BODIES])
    v3 = lambda v: [v.get(i) for i in range(3)]
    # independent check of the scale factors: joint centres of the scaled model / joint centres of the generic model
    ratio = {}
    for m, k in ((model, 0), (generic, 1)):
        for j in m.getJointSet():
            f = osim.PhysicalOffsetFrame.safeDownCast(j.get_frames(0))
            if f: ratio.setdefault((f.getParentFrame().getName(), j.getName()), [None, None])[k] = v3(f.get_translation())
    dev = [np.abs(np.array(a) - np.array(b) * scale[BODIES.index(n)]).max() * 1000 for (n, _), (a, b) in ratio.items() if n in BODIES and a and b]
    ms = model.getMarkerSet(); names = [ms.get(i).getName() for i in range(ms.getSize())]
    out = dict(bodies=BODIES, scale=scale, joint_scale_dev_mm=np.array(dev), marker_names=names)
    for f in sorted(glob.glob(base + "/IK/*.mot")):
        trial = os.path.basename(f)[:-4]
        lines = open(f).read().splitlines(); h = next(i for i, l in enumerate(lines) if l.strip() == "endheader")
        cols = lines[h + 1].split(); A = np.array([l.split() for l in lines[h + 2:] if l.strip()], float)
        A = A[np.r_[True, np.diff(A[:, 0]) > 0]]
        co = [cs.get(c) for c in cols[1:]]; rot = [c.getMotionType() == 1 or c.getName() in ("knee_angle_r_beta", "knee_angle_l_beta") for c in co]
        R, t, mk = np.empty((len(A), len(BODIES), 3, 3)), np.empty((len(A), len(BODIES), 3)), np.empty((len(A), len(names), 3))
        for i, row in enumerate(A):
            for c, r, v in zip(co, rot, row[1:]): c.setValue(st, np.radians(v) if r else v, False)
            model.realizePosition(st)
            for k, b in enumerate(BODIES):
                T = bs.get(b).getTransformInGround(st); Rm, p = T.R(), T.p()
                for a in range(3):
                    t[i, k, a] = p.get(a)
                    for q in range(3): R[i, k, a, q] = Rm.get(a, q)
            for k in range(len(names)): mk[i, k] = v3(ms.get(k).getLocationInGround(st))
        out.update({trial + "/time": A[:, 0], trial + "/R": R, trial + "/t": t, trial + "/markers": mk})
    d = os.path.join(ROOT, "outputs/oracle_keypoints/cache/poses"); os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, subj + ".npz"), **out)
    return subj, len([k for k in out if k.endswith("/R")]), float(max(dev))


if __name__ == "__main__":
    S = sorted(s for s in os.listdir(DATA) if s.startswith("subject"))
    with ProcessPoolExecutor(10) as ex:
        for r in ex.map(one, S): print(*r, flush=True)
