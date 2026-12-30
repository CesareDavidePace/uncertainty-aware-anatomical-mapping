"""Phases 2-4: every input condition through one network. Usage: run_conditions.py NET [--ik]. Output: cache/res/NET.npz (per trial, 17 landmarks, mm), cache/res/meta.json, cache/trc/NET/COND."""
import sys, yaml
from scipy.signal import butter, sosfiltfilt
from nets import *  # noqa: F403
from ideal import *  # noqa: F403
from ideal import align
from opencap_eval.ik_export_trc import write_trc  # noqa: F401
import opencap_eval.ik_export_trc as ie
KI = INPUT_KEYPOINTS.index; L = list(LOWER_EXACT_IDX); L13 = [j for j, i in enumerate(L) if i > 3]; EXC = list(json.load(open(os.path.join(OUT, "control1b_hips.json")))["excluded_body_jump_over_20deg"])
TOES = [KI(s + n) for s in "RL" for n in ("BigToe", "SmallToe")]; HEEL = [KI("RHeel"), KI("LHeel")]; ANK = [KI("RAnkle"), KI("LAnkle")]
GROUPS = dict(midHip=[5], hips_midHip=[3, 4, 5], knees=[6, 7], ankles=ANK, heels=HEEL, toes=TOES, feet=ANK + HEEL + TOES, trunk=[0, 1, 2], arms=[16, 17, 18, 19])
unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)


def frames_from_video(K):
    """axes (T, 20, 3, 3) of the segment of every keypoint, from the keypoints only (columns x forward, y up / along, z right)"""
    g = lambda n: K[:, KI(n)]
    def mk(y, z): y = unit(y); x = unit(np.cross(y, z)); return np.stack([x, y, np.cross(x, y)], -1)
    up, zp, zt = g("Neck") - g("midHip"), g("RHip") - g("LHip"), g("RShoulder") - g("LShoulder"); F = {}
    zu = unit(zp); F["pelvis"] = mk(up - (up * zu).sum(-1, keepdims=True) * zu, zp); F["torso"] = mk(up, zt)
    for s, c in (("r", "R"), ("l", "L")):
        F["femur_" + s] = mk(g(c + "Hip") - g(c + "Knee"), zp); F["tibia_" + s] = mk(g(c + "Knee") - g(c + "Ankle"), zp)
        x = unit((g(c + "BigToe") + g(c + "SmallToe")) / 2 - g(c + "Heel")); h = g(c + "Knee") - g(c + "Ankle"); z = unit(np.cross(x, h)); F["calcn_" + s] = np.stack([x, np.cross(z, x), z], -1)
        F["humerus_" + s] = mk(g(c + "Shoulder") - g(c + "Elbow"), zt); F["radius_" + s] = mk(g(c + "Elbow") - g(c + "Wrist"), zt)
    return np.stack([F[b] for b, _ in KP_DEF], 1)


def prepare(per, ref=None):
    """common interval, components of D, reference arrays"""
    z = np.load(os.path.join(ROOT, "outputs/opencap_seeds/s42__HRNet__2-cameras.npz")); F = np.load(os.path.join(ROOT, "outputs/headline_numbers/frame_set_F.npy")); Fr = {}
    for s, t, f in zip(z["subject"][F], z["trial"][F], z["frame"][F]): Fr.setdefault((s, t), set()).add(int(f))
    if ref: Fr = {k: set(np.rint((ref[k]["t"][sorted(Fr[k])] - per[k]["t"][0]) * FPS).astype(int).tolist()) for k in per}   # same instants on another time grid (nearest frame)
    W = json.load(open(os.path.join(OUT, "control23.json")))["A1_pelvis_width_source"]; H = {s: yaml.safe_load(open(os.path.join(DATA_ROOT_DEFAULT, s, "sessionMetadata.yaml"))) for s in {k[0] for k in per}}; Q = {}
    for (s, t), d in per.items():
        ok = np.flatnonzero(np.isfinite(d["kp_ideal"]).all((1, 2)) & np.isfinite(d["kp"]).all((1, 2))); a, b = ok[0], ok[-1] + 1; assert len(ok) == b - a
        tt = d["t"][a:b] + d["lag"] / FPS; S = d["subj"]; q = Q[s, t] = dict(a=a, t=d["t"][a:b], tt=tt, h=H[s]["height_m"], m=H[s]["mass_kg"], n=b - a, lag=d["lag"], prim=f"{s}/{t}" not in EXC, subj=S)
        q["ev"] = np.array([f in Fr[s, t] for f in range(a, b)]); q["V"], q["I"] = d["kp"][a:b], d["kp_ideal"][a:b]; q["root"] = d["aug_root"][a:b]
        # R1 read at t + lag
        g = d["gt_c"] + d["gt_root"][:, None]; gi = np.full((b - a, 43, 3), np.nan); j = np.arange(a, b) + d["lag"]; v = (j >= 0) & (j < len(g)); gi[v] = g[j[v]]; q["R1abs"] = gi
        q["R1"], q["R2"] = centre(gi), centre(d["virt"][a:b]); q["ev"] &= np.isfinite(q["R1"][:, L]).any((1, 2)); q["R1_nolag"] = d["gt_c"][a:b]
        S.pelvis_z = W[s]["scale_z_from_ASIS"]; q["I_B"], q["R2B"] = S.points60(t, KP_DEF, tt), centre(S.points60(t, MK_DEF, tt)); S.pelvis_z = None
        k, _ = S.index60(t, tt); R = S.z60[t + "/R"][k]; q["Rk"] = R[:, [S.b.index(x) for x, _ in KP_DEF]]; q["Rm"] = R[:, [S.b.index(MK_DEF[i][0]) for i in L]]
        D = q["V"] - q["I"]; q["g"] = D.mean((0, 1)); q["D"] = np.einsum("tnji,tnj->tni", q["Rk"], D - q["g"]); q["Fv"] = frames_from_video(q["V"]); q["Dv"] = np.einsum("tnji,tnj->tni", q["Fv"], D - q["g"]).mean(0)
    SUB = sorted({k[0] for k in Q}); P = [k for k in Q if Q[k]["prim"]]; ms = {s: np.mean([Q[k]["D"].mean(0) for k in P if k[0] == s], 0) for s in SUB}; a = np.mean(list(ms.values()), 0); msv = {s: np.mean([Q[k]["Dv"] for k in P if k[0] == s], 0) for s in SUB}
    sos = butter(4, 2, fs=60, output="sos")
    for (s, t), q in Q.items():
        m = q["D"].mean(0); w = q["D"] - m; q["c"] = dict(a=a[None], b=(ms[s] - a)[None], c=(m - ms[s])[None], w=w); q["loso"] = np.mean([v for u, v in msv.items() if u != s], 0)
        if q["n"] >= 120: lo = sosfiltfilt(sos, w, axis=0); q["c"].update(slow=lo, fast=w - lo)
    return Q


def conditions(q):
    """{name: absolute keypoints}"""
    I, V = q["I"] + q["g"], q["V"]; w = lambda *n: np.einsum("tnij,tnj->tni", q["Rk"], np.broadcast_to(sum(q["c"][k] for k in n), I.shape)); o = dict(video=V, ideal=I, ideal_B=q["I_B"] + q["g"])
    o.update(add_a=I + w("a"), add_ab=I + w("a", "b"), add_abc=I + w("a", "b", "c"), add_abcw=I + w("a", "b", "c", "w"), only_b=I + w("b"), only_c=I + w("c"), only_w=I + w("w"))
    o.update(rem_a=V - w("a"), rem_b=V - w("b"), rem_c=V - w("c"), rem_w=V - w("w"), rem_ab=V - w("a", "b"), rem_abc=V - w("a", "b", "c"))
    if "slow" in q["c"]: o.update(only_slow=I + w("slow"), only_fast=I + w("fast"), rem_slow=V - w("slow"), rem_fast=V - w("fast"))
    for n, k in GROUPS.items():
        A = I.copy(); A[:, k] = V[:, k]; B = V.copy(); B[:, k] = I[:, k]; o["ideal_with_video_" + n] = A; o["video_with_ideal_" + n] = B
    o["loso"] = V - np.einsum("tnij,nj->tni", q["Fv"], q["loso"])
    for n, ks, dv in (("wrist_0.07mm", [18, 19], 7e-5), ("trunk_0.001mm", [0, 1, 2], 1e-6), ("wrist_5mm", [18, 19], 5e-3), ("trunk_5mm", [0, 1, 2], 5e-3)):
        for ax in range(3):
            A = I.copy(); A[:, ks] += q["Rk"][:, ks][..., ax] * dv; o[f"shift_{n}_{'xyz'[ax]}"] = A
    return o


IKC = ["video", "ideal", "loso", "add_a", "add_ab", "add_abc", "rem_a", "rem_b", "rem_c", "rem_w", "video_with_ideal_toes", "ideal_with_video_toes"]
IKA = ["only_b", "only_c", "only_w"] + [p + g for p in ("video_with_ideal_", "ideal_with_video_") for g in GROUPS if g != "toes"]


def main(net):
    per = load(); Q = prepare(per); K = sorted(Q, key=lambda k: (int(k[0][7:]), k[1])); res = {}; P = {}; clo = []
    for k in K:
        q = Q[k]; C = conditions(q); clo.append((np.abs(C["add_abcw"] - q["V"]).max() * 1000, np.abs(np.linalg.norm(frames_from_video(q["V"]), axis=2) - 1).max())); step = 1 if q["n"] < 240 else 4
        for c, Y in zip(C, predict_many(net, np.stack(list(C.values())), q["h"], q["m"])):
            P.setdefault(c, {})[k] = Y[:, L]
            if "--ik" in sys.argv and (c in IKC or (net == "A" and c in IKA)):
                ie.FPS = FPS / step; write_trc(os.path.join(OUT, "cache/trc", net, c, k[0], k[1] + ".trc"), q["t"][::step], ((Y + q["root"][:, None]) * 1000)[::step], AUGMENTER_NAMES)
    nz = lambda x: np.nanmean(x, 0) * 1000
    for c, p in P.items():
        loc = {}
        for r in ("R1", "R2", "R2B"): loc[r] = {k: np.einsum("tnji,tnj->tni", Q[k]["Rm"], y - Q[k][r][:, L]) for k, y in p.items()}
        for r, l in loc.items():
            off = {s: np.nanmean([np.nanmean(v[Q[k]["ev"]], 0) for k, v in l.items() if k[0] == s and Q[k]["prim"]], 0) for s in {k[0] for k in l}}
            res[f"{c}|{r}"] = np.stack([nz(np.linalg.norm(l[k][Q[k]["ev"]], axis=2)) if k in l else np.full(17, np.nan) for k in K]); res[f"{c}|{r}|off"] = np.stack([nz(np.linalg.norm(l[k][Q[k]["ev"]] - off[k[0]], axis=2)) if k in l else np.full(17, np.nan) for k in K])
        U = []
        for k in K:
            if k not in p: U.append(np.full(17, np.nan)); continue
            q = Q[k]; e = (p[k] + q["root"][:, None] - q["R1abs"][:, L])[q["ev"]]; U.append(nz(np.linalg.norm(e - np.nanmean(e, (0, 1)), axis=2)))
        res[f"{c}|uhl"] = np.stack(U)
    res["video|R1_nolag"] = np.stack([nz(np.linalg.norm(P["video"][k] - Q[k]["R1_nolag"][:, L], axis=2)[Q[k]["ev"]]) for k in K])
    res["closure_net_mm"] = max(np.abs(P["add_abcw"][k] - P["video"][k]).max() for k in K) * 1000; os.makedirs(os.path.join(OUT, "cache/res"), exist_ok=True); np.savez(os.path.join(OUT, f"cache/res/{net}.npz"), **res)
    if net == "A":
        D = lambda f: [f"{a}/{b}" for a, b in K if f(Q[a, b])]; amp = {}
        for c in "abcw": amp[c] = (np.sqrt(np.mean([(np.broadcast_to(Q[k]["c"][c], Q[k]["D"].shape) ** 2).sum(-1).mean(0) for k in K if Q[k]["prim"]], 0)) * 1000).tolist()
        np.savez(os.path.join(OUT, "cache/res/pred_video_A.npz"), **{"/".join(k): P["video"][k] for k in K}, **{"/".join(k) + "/a": Q[k]["a"] for k in K})
        json.dump(dict(trials=["/".join(k) for k in K], n=[int(Q[k]["n"]) for k in K], n_eval=[int(Q[k]["ev"].sum()) for k in K], lag=[Q[k]["lag"] for k in K], primary=[Q[k]["prim"] for k in K], closure_input_mm=max(c[0] for c in clo), rms_component_mm=amp,
                       a_local_mm=(Q[K[0]]["c"]["a"][0] * 1000).tolist(), global_shift_mm=float(np.mean([np.linalg.norm(Q[k]["g"]) for k in K]) * 1000), root_R1_R2_shift_mm=[float(np.nanmean(np.linalg.norm((Q[k]["R1abs"][:, :2].mean(1) - per[k]["virt"][Q[k]["a"]:Q[k]["a"] + Q[k]["n"], :2].mean(1)), axis=1)) * 1000) for k in K]), open(os.path.join(OUT, "cache/res/meta.json"), "w"))
    print(net, len(P), "conditions; closure input", max(c[0] for c in clo), "net", res["closure_net_mm"], flush=True)


if __name__ == "__main__": main(sys.argv[1])
