"""Part III: shared.py (II.2), unchanged, on any detector / camera configuration. Usage: shared9.py CONFIG [analyse]. Output: outputs/uncertainty_eval/configs9/shared_<CONFIG>.json (HRNet__2-cameras: check against shared_error.json).
Frames: the instants of the frame set F on the time grid of the configuration (nearest frame). Needs: configs9.py grid, body_poses.py, body_poses60.py TAG."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from configs9 import C, CONFIGS, MAIN, ROOT, tag, windows  # noqa: F401
import numpy as np
import shared, run_conditions as rc
from ideal import Subject, KP_DEF, MK_DEF, align, MAX_LAG, FPS
F_ROOT = C + "/f_rows"


def f_rows(meta, per):
    """subject, trial, frame of the rows of s42__HRNet__2-cameras.npz (order of run_inference.unwindow), of which F is the mask; prepare() reads them from there"""
    r = [(s, t, a + f) for s, t, _, a, o in meta for f in range(o, 60)]; F = np.load(ROOT + "/outputs/headline_numbers/frame_set_F.npy"); assert len(r) == len(F)
    os.makedirs(F_ROOT + "/outputs/opencap_seeds", exist_ok=True); s, t, f = (np.array(x) for x in zip(*r)); np.savez(F_ROOT + f"/outputs/opencap_seeds/tmp{os.getpid()}.npz", subject=s, trial=t, frame=f)
    os.replace(F_ROOT + f"/outputs/opencap_seeds/tmp{os.getpid()}.npz", F_ROOT + "/outputs/opencap_seeds/s42__HRNet__2-cameras.npz"); d = F_ROOT + "/outputs/headline_numbers"
    if not os.path.lexists(d):
        try: os.symlink(ROOT + "/outputs/headline_numbers", d)
        except FileExistsError: pass
    return s[F], t[F], f[F]


def load(c):
    """ideal.load for any configuration"""
    _, per, fl = windows(c); S = {s: Subject(s, tag(c)) for s in sorted({k[0] for k in per})}
    for (s, t), d in per.items():
        i0 = S[s].points60(t, KP_DEF, d["t"]); ok = np.isfinite(i0).all((1, 2)) & np.isfinite(d["kp"]).all((1, 2)); a, b = np.flatnonzero(ok)[[0, -1]]; assert ok[a:b + 1].all()
        _, _, lag, _ = align(i0[a:b + 1] * 1000, d["kp"][a:b + 1] * 1000, max_lag=MAX_LAG); tt = d["t"] + lag / FPS
        d.update(lag=int(lag), kp_ideal0=i0, kp_ideal=S[s].points60(t, KP_DEF, tt), virt=S[s].points60(t, MK_DEF, tt), virt0=S[s].points60(t, MK_DEF, d["t"]), subj=S[s])
    return per, fl


def inputs(c):
    meta, ref, _ = windows(MAIN); f_rows(meta, ref); per, fl = load(c); rc.ROOT = F_ROOT; return rc.prepare(per, None if c == MAIN else ref), fl


if __name__ == "__main__":
    c = sys.argv[1]; D = f"{C}/shared9/{c}"; os.makedirs(D + "/cache", exist_ok=True); shared.O = D
    if "analyse" not in sys.argv: shared.prepare, shared.load = (lambda x: x), (lambda: inputs(c)[0]); shared.main()
    shared.analyse(); d = ROOT + "/outputs/uncertainty_eval/configs9"; os.makedirs(d, exist_ok=True); os.replace(D + "/shared_error.json", f"{d}/shared_{c}.json")
