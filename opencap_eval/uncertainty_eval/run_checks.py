"""Part II.1. The scripts of opencap_eval/revision_checks (V1-V7, G4 of V8), build_base, v5_overlap_inference and calibration, UNCHANGED in the analysis, on the corrected networks.
Only names are replaced in memory: seeds, folders of predictions / IK / outputs, 'mc42' -> first seed of the series. Usage: run_checks.py SERIES MODE STEP...
SERIES A B C; MODE W (warm-up, K = 19), S (original, all of F). STEP: base v1 v2 v3 v4 v5o v5 v6 v7 g4 cal. Output: outputs/uncertainty_eval/checks/<SERIES>_<MODE>/.
Mode W: windows and positions used by V4 are those of the original windows; the first 19 frames of every trial are missing."""
import json, multiprocessing as mp, os, re, sys, types
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(_v, "1")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")); RC = ROOT + "/opencap_eval/revision_checks"; sys.path[:0] = [ROOT, RC]
S, M, STEPS = sys.argv[1], sys.argv[2], sys.argv[3:]; SEEDS = dict(A=(43, 44, 45, 46, 47), B=(48, 49, 50, 51, 52), C=(53, 54, 55, 56, 57))[S]; F0 = SEEDS[0]
PRED = f"results/revision/new_{S}/" + dict(W="pred_without", S="pred")[M]; OUT = f"outputs/uncertainty_eval/checks/{S}_{M}"; IK = f"outputs/uncertainty_eval/cache/ik/{S}_{M}"
os.environ["UAM_CKPT_DIR"] = ROOT + "/checkpoints"; os.makedirs(f"{ROOT}/{OUT}/cache", exist_ok=True)


def sub(t, *pairs):
    for a, b in pairs:
        assert a in t, a
        t = t.replace(a, b)
    return t


def module(name, text, path):
    m = types.ModuleType(name); m.__file__ = path; sys.modules[name] = m; exec(compile(text, path, "exec"), m.__dict__); return m


def run(name, *pairs):
    """execute a script as __main__ with textual replacements; children are forked, so that they see it"""
    p = f"{RC}/{name}.py"; t = open(p).read().replace("mc42", f"mc{F0}"); t = sub(t, *pairs); m = types.ModuleType("__main__"); m.__file__ = p; sys.modules["__main__"] = m
    try: exec(compile(t, p, "exec"), m.__dict__)
    except SystemExit: pass


def main():
    mp.set_start_method("fork", force=True); st = f"{SEEDS}"
    import opencap_eval.ik_model_analysis as ima, opencap_eval.joint_angles as ja, opencap_eval.joint_angles_members as jm
    ima.D = f"{ROOT}/{IK}"; ja.IKD = jm.IKD = ima.D + "/ik"; jm.MEM = [f"hyb_m{s}" for s in SEEDS]
    if "base" in STEPS:
        import numpy as np
        z, r = np.load(f"{ROOT}/{PRED}/s{F0}__HRNet__2-cameras.npz"), np.load(ROOT + "/outputs/opencap_seeds/s42__HRNet__2-cameras.npz"); F = np.load(ROOT + "/outputs/headline_numbers/frame_set_F.npy")
        k = lambda q: np.char.add(np.char.add(np.char.add(np.char.add(q["subject"], "/"), q["trial"]), "/"), q["frame"].astype(str))
        np.save(f"{ROOT}/{OUT}/cache/F.npy", np.isin(k(z), k(r)[F]))
        run("build_base", ("SEEDS = \"HRNet__2-cameras\", (42, 43, 44, 45, 46, 47)", f"SEEDS = \"HRNet__2-cameras\", {st}"), ("outputs/revision_checks/cache", OUT + "/cache"), ("outputs/opencap_seeds/s{s}__{CFG}.npz", PRED + "/s{s}__{CFG}.npz"),
            ("if s == 42:", f"if s == {F0}:"), ("outputs/headline_numbers/frame_set_F.npy", OUT + "/cache/F.npy"), ("ProcessPoolExecutor(12)", "ProcessPoolExecutor(6)"),
            ("pos[j] = D[\"frame\"][j] - (f0 if f0 + 60 <= len(i) else len(i) - 60)", "N_ = fr.max() + 1; f1 = 0 if (f0 < 60 and N_ >= 60) else f0; pos[j] = D[\"frame\"][j] - (f1 if f1 + 60 <= N_ else N_ - 60)"))
    t = sub(open(RC + "/rc_common.py").read(), ("SEEDS = (42, 43, 44, 45, 46, 47)", f"SEEDS = {st}"), ("\"outputs/revision_checks\"", f"\"{OUT}\""), ("published networks (MC seeds 42-47; ensemble 43-47)", f"corrected networks, series {S}, seeds {F0}-{SEEDS[-1]}, inference {M}"), ("os.environ.get(\"RC_WORKERS\", 14)", "os.environ.get(\"RC_WORKERS\", 7)"))
    module("rc_common", t, RC + "/rc_common.py")
    for s in STEPS:
        if s == "v5o": run("v5_overlap_inference", ("(43, 44, 45, 46, 47)", st), ("ProcessPoolExecutor(6)", "ProcessPoolExecutor(5)"))
        elif s in ("v1", "v2", "v3", "v5", "v6", "v7"): run(dict(v1="v1_ensemble_vs_mc", v2="v2_worst_frames", v3="v3_within_trial_triage", v5="v5_position", v6="v6_posture", v7="v7_ankle")[s])
        elif s == "v4": run("v4_window_level", ("results/revision/position_published/", f"results/revision/position_new_{S}/"),
                            ("    comp = json.load", "    save(dict(definitions=__doc__, video=out, windows_and_min_n=drop, training_domain_rho_clip=train), \"v4_window_level.json\"); raise SystemExit\n    comp = json.load"))
        elif s == "g4":
            t = open(RC + "/v8_text_checks.py").read().replace("mc42", f"mc{F0}"); i = t.index("def medians"); module("v3_within_trial_triage", open(RC + "/v3_within_trial_triage.py").read().replace("mc42", f"mc{F0}").split('if __name__ == "__main__"')[0], RC + "/v3.py")
            ns = module("g4mod", t[:i], RC + "/v8_text_checks.py"); json.dump(ns.g4(), open(f"{ROOT}/{OUT}/v8_g4.json", "w"), indent=1)
        elif s == "cal":
            import numpy as np
            from concurrent.futures import ProcessPoolExecutor
            import opencap_eval.calibration as cal
            z = np.load(f"{ROOT}/{PRED}/s{F0}__HRNet__2-cameras.npz"); R = dict(n_frames=len(z["frame"]), ensemble=cal.calib(z["mu_en"], z["var_en"], z["gt_c"], z["subject"]), mc={})
            for q in SEEDS: y = np.load(f"{ROOT}/{PRED}/s{q}__HRNet__2-cameras.npz"); R["mc"][f"s{q}"] = cal.calib(y["mu_mc"], y["var_mc"], z["gt_c"], z["subject"])
            json.dump(R, open(f"{ROOT}/{OUT}/calibration.json", "w"), indent=1); print({v: (round(R["ensemble"][v]["ece"], 3), round(R["ensemble"][v]["coverage@95"], 3)) for v in ("raw", "scale_only_loso", "bias_corrected", "recalibrated")})
        if s != "base": print("done", S, M, s, flush=True)


if __name__ == "__main__": main()
