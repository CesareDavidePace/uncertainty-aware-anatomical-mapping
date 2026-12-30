"""Are the 20 synthetic keypoints of the training corpus the markers of LaiUhlrich2022_markers_openpose.xml (opencap-core)?
World = R diag(s) p + t for every body, with local positions p from LaiUhlrich2022_markers_augmenter.xml (targets).
pelvis, tibia: the affine map is fitted on the targets only and used to PREDICT the keypoints (error in mm).
torso, calcn : only 3 targets, so targets and keypoints are fitted together (6 points, 18 equations, 12 unknowns): residual in mm;
               in every fit the three axes must also stay orthogonal (largest cosine reported).
arms         : elbow and wrist do not have enough points; only the ratios of distances are compared (see check in RATIOS)."""
import json, os, xml.etree.ElementTree as ET
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "../.."))
KP = ["Neck", "RShoulder", "LShoulder", "RHip", "LHip", "midHip", "RKnee", "LKnee", "RAnkle", "LAnkle", "RHeel", "LHeel", "RSmallToe", "LSmallToe", "RBigToe", "LBigToe", "RElbow", "LElbow", "RWrist", "LWrist"]
B = ["r.ASIS", "L.ASIS", "r.PSIS", "L.PSIS", "r_knee", "r_mknee", "r_ankle", "r_mankle", "r_toe", "r_5meta", "r_calc", "L_knee", "L_mknee", "L_ankle", "L_mankle", "L_toe", "L_calc", "L_5meta", "r_shoulder", "L_shoulder", "C7"]
ARM = ["r_lelbow", "r_melbow", "r_lwrist", "r_mwrist", "L_lelbow", "L_melbow", "L_lwrist", "L_mwrist"]
C = ["r_thigh1", "r_thigh2", "r_thigh3", "L_thigh1", "L_thigh2", "L_thigh3", "r_sh1", "r_sh2", "r_sh3", "L_sh1", "L_sh2", "L_sh3", "RHJC", "LHJC"]


def markers(f):
    o = {}
    for m in ET.parse(os.path.join(HERE, "reference", f)).getroot().iter("Marker"):
        p = m.find("socket_parent_frame")
        o[m.get("name").replace("_study", "")] = (p.text.strip().split("/")[-1], np.array(m.find("location").text.split(), float))
    return o


def kabsch(P, Q):                                   # Q (T,n,3) = R P + t
    p0, q0 = P.mean(0), Q.mean(1, keepdims=True)
    U, _, Vt = np.linalg.svd(np.einsum("ni,tnj->tij", P - p0, Q - q0))
    D = np.tile(np.eye(3), (len(Q), 1, 1)); D[:, 2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = np.transpose(U @ D @ Vt, (0, 2, 1))
    return R, q0[:, 0] - np.einsum("tij,j->ti", R, p0)


def affine(P, Q):
    """world = X^T [p 1]; returns the residual (mm) per point and, for the linear part, the 3 scales and the largest cosine between axes"""
    A = np.c_[P, np.ones(len(P))]
    X = np.einsum("in,tnj->tij", np.linalg.pinv(A), Q)
    r = np.linalg.norm(np.einsum("ni,tij->tnj", A, X) - Q, axis=2).mean(0) * 1000
    L = X[:, :3]; n = np.linalg.norm(L, axis=2); u = L / n[..., None]
    return X, r, n.mean(0), float(np.abs([(u[:, a] * u[:, b]).sum(-1) for a, b in ((0, 1), (0, 2), (1, 2))]).max())


def main():
    aug, defs = markers("LaiUhlrich2022_markers_augmenter.xml"), {k: markers(f"LaiUhlrich2022_markers_{k}.xml") for k in ("openpose", "mmpose")}
    Z = np.load(os.path.join(ROOT, "outputs/oracle_keypoints/cache/training_sample.npz"))
    fit, ratios = {}, []; err = {k: {n: {} for n in KP} for k in defs}; info = {}; prop = {}
    for d in sorted(int(k[1:]) for k in Z.files if k[0] == "x"):
        x, y = Z[f"x{d}"], Z[f"y{d}"]
        arms = x.shape[2] == 62
        lab = B + ARM + C if arms else B + C
        nk = 20 if arms else 16
        h = x[:, 0, -2]
        info[d] = dict(n=len(x), arms=arms, height=[float(h.min()), float(h.max())], pelvis_width=float(np.linalg.norm(y[:, 0, :3] - y[:, 0, 3:6], axis=1).mean()))
        for c in range(len(x)):
            X, Y = x[c, :, :nk * 3].reshape(60, nk, 3), y[c].reshape(60, -1, 3)
            for body in sorted({v[0] for v in aug.values()}):
                on = [i for i, n in enumerate(lab) if aug[n][0] == body]
                for df, K in defs.items():
                    ks = [n for n in KP[:nk] if n in K and K[n][0] == body]
                    if not ks or len(on) < 3: continue
                    P, Pk = np.array([aug[lab[i]][1] for i in on]), np.array([K[n][1] for n in ks])
                    Q, Qk = Y[:, on], X[:, [KP.index(n) for n in ks]]
                    if len(on) >= 5:
                        A, r, sc, cos = affine(P, Q)
                        e = np.linalg.norm(np.einsum("ki,tij->tkj", np.c_[Pk, np.ones(len(ks))], A) - Qk, axis=2).mean(0) * 1000
                    elif len(ks) == 3:
                        _, r, sc, cos = affine(np.r_[P, Pk], np.concatenate([Q, Qk], 1)); e = r[len(on):]
                    else: continue
                    for n, v in zip(ks, e): err[df][n].setdefault(d, []).append(float(v))
                    if df == "openpose":
                        fit.setdefault(body, []).append([d, r[:len(on)].max(), cos, *sc])
            if arms:
                for sd, a, b in (("R", "r", 1), ("L", "L", -1)):
                    K = defs["openpose"]; hum = f"humerus_{a.lower()}"
                    le, me, el = Y[:, lab.index(a + "_lelbow")], Y[:, lab.index(a + "_melbow")], X[:, KP.index(sd + "Elbow")]
                    P = [aug[a + "_lelbow"][1], aug[a + "_melbow"][1], K[sd + "Elbow"][1]]
                    dist = lambda u, v: np.linalg.norm(u - v, axis=-1).mean()
                    w = [dist(le, me), dist(le, el), dist(me, el)]; m = [dist(P[0], P[1]), dist(P[0], P[2]), dist(P[1], P[2])]
                    ratios.append([d, w[0] / m[0], w[1] / m[1], w[2] / m[2]])
    out = dict(datasets=info, error_mm={k: {n: {str(d): dict(median=float(np.median(v)), max=float(np.max(v)), n_nan=int(np.isnan(v).sum())) for d, v in e.items()} for n, e in w.items() if e} for k, w in err.items()})
    out["targets_fit"] = {b: dict(max_residual_mm=float(np.max([r[1] for r in v])), max_cosine=float(np.max([r[2] for r in v])), scale_median=np.median([r[3:] for r in v], 0).tolist(), scale_min=np.min([r[3:] for r in v], 0).tolist(), scale_max=np.max([r[3:] for r in v], 0).tolist()) for b, v in fit.items()}
    R = np.array(ratios); out["elbow_distance_ratios"] = dict(columns=["lateral-medial", "lateral-keypoint", "medial-keypoint"], median=np.median(R[:, 1:], 0).tolist(), max_relative_spread=float((R[:, 1:].max(1) / R[:, 1:].min(1) - 1).max()))
    json.dump(out, open(os.path.join(ROOT, "outputs/oracle_keypoints/check_definition.json"), "w"), indent=1)
    print(info); print(json.dumps(out['targets_fit'], indent=0)); print(out['elbow_distance_ratios'])
    for k in err:
        print(k); [print(f"  {n:10s}", " ".join(f"{d}:{np.nanmedian(v):.2f}/{np.nanmax(v):.2f}" for d, v in e.items())) for n, e in err[k].items() if e]


if __name__ == "__main__":
    main()
