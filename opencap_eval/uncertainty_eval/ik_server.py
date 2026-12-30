"""Part V.2. Inputs of the IK on the server, HRNet 2 cameras. Steps (environment: LABVALIDATION_DIR, UAM_CKPT_DIR=checkpoints):
ik_server.py trc            TRC of en, hyb_en and the five members, A B C x W S, from the predictions of video_inference.py (results/revision/new_*/pred_without = W, pred = S)
(then ik_run.py in the opensim environment on outputs/uncertainty_eval/cache/ik/<S>_<M>/{trc,ik}/<source>)
ik_server.py base S M       frame table of build_base.py, unchanged (same replacements as run_checks.py; F rebuilt from the windows)
ik_server.py claims [S M]   claims.py, unchanged, output claims_server.json; with S M only the comparison of that cell with claims.json"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")); H = ROOT + "/opencap_eval/uncertainty_eval"; SEED = dict(A=(43, 44, 45, 46, 47), B=(48, 49, 50, 51, 52), C=(53, 54, 55, 56, 57)); PRED = dict(W="pred_without", S="pred")


def trc(a):
    import subprocess
    s, m = a; q = SEED[s]; return subprocess.run([sys.executable, ROOT + "/opencap_eval/ik_export_trc.py", f"{ROOT}/results/revision/new_{s}/{PRED[m]}/s{q[0]}__HRNet__2-cameras.npz", f"{ROOT}/outputs/uncertainty_eval/cache/ik/{s}_{m}/trc", "--sources", "en", "hyb_en", *[f"hyb_m{x}" for x in q]], capture_output=True, text=True, check=True).stdout


def base(s, m):
    sys.argv = ["run_checks.py", s, m]; sys.path[:0] = [H, ROOT, ROOT + "/opencap_eval/revision_checks"]
    import numpy as np, multiprocessing as mp, run_checks as R
    import opencap_eval.ik_model_analysis as ima, opencap_eval.joint_angles as ja, opencap_eval.joint_angles_members as jm
    from configs9 import MAIN, windows
    from shared9 import f_rows
    mp.set_start_method("fork", force=True); ima.D = f"{ROOT}/{R.IK}"; ja.IKD = jm.IKD = ima.D + "/ik"; jm.MEM = [f"hyb_m{x}" for x in R.SEEDS]; meta, per, _ = windows(MAIN); ok = set(zip(*(np.asarray(x).tolist() for x in f_rows(meta, per))))
    z = np.load(f"{ROOT}/{R.PRED}/s{R.F0}__HRNet__2-cameras.npz"); np.save(f"{ROOT}/{R.OUT}/cache/F.npy", np.array([k in ok for k in zip(z["subject"].tolist(), z["trial"].tolist(), z["frame"].tolist())]))
    R.run("build_base", ("SEEDS = \"HRNet__2-cameras\", (42, 43, 44, 45, 46, 47)", f"SEEDS = \"HRNet__2-cameras\", {R.SEEDS}"), ("outputs/revision_checks/cache", R.OUT + "/cache"), ("outputs/opencap_seeds/s{s}__{CFG}.npz", R.PRED + "/s{s}__{CFG}.npz"),
          ("if s == 42:", f"if s == {R.F0}:"), ("outputs/headline_numbers/frame_set_F.npy", R.OUT + "/cache/F.npy"),
          ("pos[j] = D[\"frame\"][j] - (f0 if f0 + 60 <= len(i) else len(i) - 60)", "N_ = fr.max() + 1; f1 = 0 if (f0 < 60 and N_ >= 60) else f0; pos[j] = D[\"frame\"][j] - (f1 if f1 + 60 <= N_ else N_ - 60)"))


TOL = dict(rho=(.005, .01), unit=(.01, .02))


def compare(new, old, cells):
    """non-MC quantities that use the IK or the Uhlrich error; estimate and interval limits against the tolerances of V.2"""
    L = []
    for c in cells:
        for k, a in new["cells"][c].items():
            b = old["cells"][c][k]
            if "mc" in k or "MC" in k or not any(w in k for w in ("ik", "Uhl", "ang", "ankle")): continue
            for q, x, y in ([(k, a, b)] if "estimate" in a else [(f"{k} / {g}", a[g], b[g]) for g in ("error_all", "global_selection", "within_trial", "global_minus_within")]):
                t = TOL["unit" if "gain50" in k else "rho"]; d, e = abs(x["estimate"] - y["estimate"]), max(abs(i - j) for i, j in zip(x["ci_95"], y["ci_95"])); L.append((c, q, x["estimate"], y["estimate"], d, e, d <= t[0] and e <= t[1], (x["ci_95"][0] > 0, x["ci_95"][1] < 0) == (y["ci_95"][0] > 0, y["ci_95"][1] < 0)))
    return L


def claims(only=None):
    import json
    sys.path[:0] = [H, ROOT, ROOT + "/opencap_eval/revision_checks"]; O = ROOT + "/outputs/uncertainty_eval"; old = json.load(open(O + "/claims.json"))
    if only:
        import claims as K
        from rc_common import boot_mean, summ, sdiff
        a, V, G, si, n, _ = K.values(only); b = lambda v: boot_mean(v, si); c = {f"rho {t} {k}": summ(b(v)) for (t, k), v in V.items()}
        for t, x, y in (("RR", "ens", "ik"), ("Uhl", "ens", "ik"), ("ang", "u_ang", "ik"), ("ang", "u_ang", "ens"), ("ang", "ens", "ik"), ("ankle", "u_ang", "ik")): c[f"rho {t} {x} - {y}"] = sdiff(b(V[t, x]), b(V[t, y]))
        for k in ("ens", "ik"): c[f"rho {k}, RR - Uhl"] = sdiff(b(V["RR", k]), b(V["Uhl", k]))
        for t, (gp, wf, wt, e0) in G.items(): c[f"gain50 {t}"] = dict(error_all=summ(e0), global_selection=summ(gp), within_trial=summ(wf), global_minus_within=sdiff(gp, wf))
        new = dict(cells={"|".join(only): c}); print("frames", n, "Mac", old["meta"]["frames"]["|".join(only)])
    else:
        t = open(H + "/claims.py").read(); assert t.count("/claims.json") == 1; g = {"__name__": "claims_srv", "__file__": H + "/claims.py"}
        import runpy, tempfile
        p = H + "/_claims_server_tmp.py"; open(p, "w").write(t.replace("/claims.json", "/claims_server.json"))
        try: os.system(f"{sys.executable} {p} > {O}/cache/claims_server.log 2>&1")
        finally: os.remove(p)
        new = json.load(open(O + "/claims_server.json"))
    L = compare(new, old, list(new["cells"])); bad = [x for x in L if not x[6]]; w = lambda u: max((x for x in L if ("gain50" in x[1]) == u), key=lambda x: x[4])
    print("compared", len(L), "outside tolerance", len(bad), "| sign of the interval changed", [x[:2] for x in L if not x[7]]); print("largest rho difference", w(False)); print("largest gain/error difference", w(True)); print("largest CI-limit difference", max(L, key=lambda x: x[5])); [print("  OUT", x) for x in bad]
    json.dump(dict(tolerances=TOL, compared=len(L), outside=len(bad), rows=[dict(cell=x[0], quantity=x[1], server=x[2], mac=x[3], diff=x[4], ci_diff=x[5], ok=bool(x[6]), same_ci_sign=bool(x[7])) for x in L]), open(O + f"/ik_server_vs_mac{'_' + '_'.join(only) if only else ''}.json", "w"), indent=1)


if __name__ == "__main__":
    k = sys.argv[1]
    if k == "trc":
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(6) as ex: [print(x.strip()) for x in ex.map(trc, [(s, m) for s in SEED for m in PRED])]
    elif k == "base": base(*sys.argv[2:4])
    else: claims(tuple(sys.argv[2:4]) or None)
