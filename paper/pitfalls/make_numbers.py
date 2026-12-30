"""numbers.tex: every number of the manuscript, read from the JSON files computed on the server (outputs/uncertainty_eval/) or, for the design, from the training configuration and K.json.
Use in the text: \\val{key}. Keys: <name> estimate, <name>.ci "low to high", <name>.t "estimate [low, high]" for tables. No statistic is computed here: only rounding, counting, minimum and maximum."""
import json, os, re
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")); O = ROOT + "/outputs/uncertainty_eval/"; J = lambda n: json.load(open(O + n + ".json")); V = {}
CL, CF, AU, MC, ME, CA, SI, SP, SH = (J(n) for n in ("claims_server", "claims_configs", "ause_configs", "mc_seeds", "mechanism", "calibration_server", "simple_signals", "split_error", "configs9/shared_HRNet__2-cameras")); MAIN = "HRNet__2-cameras"; NAMES = list(CF["configs"])


def s(x, n):
    t = f"{x:.{n}f}"; t = t[1:] if float(t) == 0 and t[0] == "-" and x == 0 else t; return t.replace("-", "$-$")


def put(k, v, src): assert k not in V, k; V[k] = (v, src)


def ci(k, d, n, src, nt=None):
    a, (l, h) = d["estimate"], d["ci_95"]; nt = nt or n; put(k, s(a, n), src); put(k + ".ci", f"{s(l, n)} to {s(h, n)}", src); put(k + ".t", f"{s(a, nt)} [{s(l, nt)}, {s(h, nt)}]", src)


# design: configuration of the networks, K.json, meta blocks
y = open(ROOT + "/configs/lstm_s43.yaml").read(); Y = lambda k, i=0: re.findall(rf"^\s*{k}: ([\d.]+)\s*$", y, re.M)[i]
for k, n in (("num_joints_in", "keypoints"), ("num_joints_out", "landmarks"), ("maxlen", "window"), ("hidden_size", "hidden"), ("depth", "layers"), ("drop_rate", "dropout"), ("weight_decay", "wd"), ("batch_size", "batch"), ("epochs", "epochs"), ("patience", "patience"), ("max_degrees_y", "rotation"), ("min_factor", "scalemin"), ("max_factor", "scalemax"), ("lambda_3d_velocity", "lambdav"), ("lambda_bone_length_prior", "lambdab")): put("design." + n, Y(k), "configs/lstm_s43.yaml")
mir = y[y.index("  mirror:"):]; put("design.mirrorp", re.search(r"probability: ([\d.]+)", mir).group(1), "configs/lstm_s43.yaml"); lr = float(Y("lr")); assert lr == 1e-4; put("design.lr", "$10^{-4}$", "configs/lstm_s43.yaml")
KJ = {q: json.load(open(f"{ROOT}/results/revision/position_new_{q}/K.json")) for q in "ABC"}; k0 = ME["meta"]["K"]; w = int(Y("maxlen")); put("design.K", str(k0), "mechanism.json meta"); put("design.stride", str(w - k0), "window - K"); put("design.Kfirst", str(k0 + 1), "K + 1")
[put(f"design.K.{q}", str(KJ[q]["K"]), f"results/revision/position_new_{q}/K.json") for q in "ABC"]; put("design.passes", str(MC["meta"]["mc_samples"]), "mc_seeds.json"); put("design.nboot", str(CL["meta"]["n_boot"]), "claims_server.json"); put("design.datasets", str(SP["meta"]["datasets"]), "split_error.json")
P = "PROTOCOL.md, not in a JSON file"
for k, v in (("design.evallandmarks", "17"), ("design.minframes", "30"), ("design.fps", "60"), ("design.lagmax", "0.3"), ("design.ausefractions", "100"), ("design.share.threshold", "0.10"), ("design.rho.threshold", "0.5"), ("design.r.threshold", "0.71"), ("design.opensim", "4.5.1"), ("design.steadylow", "40"), ("design.steadyhigh", "59"), ("design.steadytol", "10"), ("design.K.published", "19"), ("design.dof", "10"), ("design.half", "50"), ("design.nominal", "95"), ("design.expframes", "41"), ("design.accpos", "30--59"), ("design.v03", "0.3"), ("seeds.list.A", "43--47"), ("seeds.list.B", "48--52"), ("seeds.list.C", "53--57")): put(k, v, P)
put("share.about", "95", "wording of CLAIMS_FINAL.md, claim 3 (0.955-0.956)"); put("design.corpus", "16", "PREPRINT_CHECK.md, Falisse et al. 2025")
g = lambda n: f"{int(n):,}".replace(",", "{,}")
R = SP["results"]
for k in ("test", "val", "train"): put(f"subjects.{k}", str(R[f"A|frames_30_59|{k}"]["n_subjects"]), "split_error.json")
CC, VE = J("corpus_counts"), J("v03_video_error"); assert all(CC["controls"].values()) and all(CC["total"][k]["subjects"] == R[f"A|frames_30_59|{k}"]["n_subjects"] for k in CC["total"]) and CC["total"]["val"]["clips"] == KJ["A"]["validation_clips"] and CC["total"]["test"]["clips"] == R["A|frames_30_59|test"]["n_clips"]; [put(f"clips.{k}", g(CC["total"][k]["clips"]), "corpus_counts.json") for k in CC["total"]]
put("clips.persubject", str(SP["meta"]["max_clips_per_train_subject"]), "split_error.json")
F = CL["meta"]["frames"]; put("frames.W", g(F["A|W"]), "claims_server.json"); put("frames.S", g(F["A|S"]), "claims_server.json"); put("trials", str(CF["configs"][MAIN]["trials"]), "claims_configs.json"); put("trials.shared", str(ME["meta"]["trials"]), "mechanism.json"); put("trials.excluded", str(CF["configs"][MAIN]["trials"] - ME["meta"]["trials"]), "difference of the two"); put("frames.shared", g(ME["meta"]["frames"]), "mechanism.json"); put("mech.windows", str(ME["meta"]["windows"]), "mechanism.json"); put("mech.windowtrials", str(ME["meta"]["trials_with_windows"]), "mechanism.json"); put("trials.hahp", str(CF["configs"]["OpenPose_highAccuracy__2-cameras"]["trials"]), "claims_configs.json"); put("trials.def2", str(CF["configs"]["OpenPose_default__2-cameras"]["trials"]), "claims_configs.json")
# accuracy
for q, n in (("A", "A"), ("B", "B"), ("C", "C"), ("v0.3", "v03")):
    for k in ("test", "train"): ci(f"acc.{k}.{n}", R[f"{q}|frames_30_59|{k}"], 1, "split_error.json"); put(f"acc.ds.{k}.{n}", s(R[f"{q}|frames_30_59|{k}"]["mean_over_datasets"], 1), "split_error.json")
z = VE["W"]; assert z["frames"] == F["A|W"] and all(z["ours_minus_v03_mm"][q]["ci_95"][0] > 0 and abs(z["error_mm"][q]["estimate"] - CL["cells"][f"{q}|W"]["gain50 RR, u_t"]["error_all"]["estimate"]) < 1e-6 for q in "ABC"); ci("v03.video", z["error_mm"]["v0.3"], 1, "v03_video_error.json"); [ci(f"v03.minus.{q}", z["ours_minus_v03_mm"][q], 1, "v03_video_error.json") for q in "ABC"]
for q in "ABC":
    c = CL["cells"][f"{q}|W"]; S = "claims_server.json"; X = CL["across"][q]; RR, UH = X["RR: advantage of the ensemble"], X["Uhl: advantage of the ensemble"]
    [put(f"abs.{b}.{q}", s(c["gain50 RR, u_t"][k]["estimate"], 1), S) for b, k in (("global", "global_selection"), ("within", "within_trial"))]
    for t, k, n in (("rr", "RR, u_t", 2), ("mc", "RR, MC", 2), ("uhl", "Uhl, u_t", 2), ("ang", "ang, u_t", 2)):
        z = c["gain50 " + k]
        for a, b in (("error_all", "all"), ("global_selection", "global"), ("within_trial", "within"), ("global_minus_within", "diff")): ci(f"gain.{t}.{b}.{q}", z[a], 1 if b == "all" else n, S)
    for m, a in (("W", "W"), ("S19", "S"), ("S19 - W", "delta")): ci(f"adv.{a}.{q}", RR[m], 2 if a == "delta" else 3, S, 3); ci(f"advuhl.{a}.{q}", UH[m], 2, S, 3)
    ci(f"adv4.W.{q}", RR["W"], 4, S); up = [x["ci_95"][1] for x in MC["series"][q]["W"]["ens_minus_mc"]]; put(f"seeds.upper.min.{q}", s(min(up), 4), "mc_seeds.json"); put(f"seeds.upper.max.{q}", s(max(up), 4), "mc_seeds.json")
    ci(f"mc.delta.{q}", X["RR: mc, S19 - W"], 3, S, 3); ci(f"ens.delta.{q}", X["RR: ens, S19 - W"], 3, S, 3); ci(f"uang.ik.{q}", X["u_ang - ik, angles"]["W"], 2, S, 3); ci(f"rho.ens.W.{q}", c["rho RR ens"], 2, S, 3)
    ci(f"rho.ens.S.{q}", CL["cells"][f"{q}|S19"]["rho RR ens"], 2, S, 3); ci(f"rho.mc.W.{q}", c["rho RR mc"], 2, S, 3); ci(f"rho.mc.S.{q}", CL["cells"][f"{q}|S19"]["rho RR mc"], 2, S, 3)
    z = AU["configs"][MAIN][q]["nause"]; S = "ause_configs.json"
    for a, b in (("W", "W"), ("S19", "S")): ci(f"nause.adv.{b}.{q}", z[a]["advantage"], 3, S, 3); ci(f"nause.ens.{b}.{q}", z[a]["ens"], 2, S, 3); ci(f"nause.mc.{b}.{q}", z[a]["mc"], 2, S, 3)
    ci(f"nause.delta.{q}", z["advantage_S19_minus_W"], 2, S, 3)
    z = MC["series"][q]; S = "mc_seeds.json"; d = z["advantage_S19_minus_W"]; put(f"seeds.min.{q}", s(d["min"], 3), S); put(f"seeds.max.{q}", s(d["max"], 3), S); [put(f"seeds.sd.{a}.{q}", s(z[b]["rho_mc"]["sd"], 3), S) for a, b in (("W", "W"), ("S", "S19"))]
    for r in ("R1", "R2"): z = SH[f"V|W|{r}|{q}|primary"]; S = "configs9/shared_HRNet__2-cameras.json"; ci(f"share.{r}.{q}", z["shared_share_corrected"], 0 + 3, S)
    z = SH[f"V|W|R1|{q}|primary"]; [ci(f"rms.{b}.{q}", z[a], 1, S) for a, b in (("rms_member_mm", "member"), ("rms_ensemble_mm", "mean"), ("rms_between_members_mm", "between"))]; [ci(f"part.{b}.{q}", z["parts_lab"][a], 2, S) for a, b in (("subject_offset", "subject"), ("trial_offset", "trial"), ("within_trial", "within"))]
    z = CA["series"][f"{q}_W"]; S = "calibration_server.json"
    for a, b in (("raw", "raw"), ("scale_only_loso", "scaled")): put(f"cov.{b}.{q}", s(100 * z[a]["coverage@95"], 1), S); put(f"cov.{b}.int.{q}", s(100 * z[a]["coverage@95"], 0), S); put(f"ece.{b}.{q}", s(z[a]["ece"], 3), S)
    S = "mechanism.json"
    for r in ("R1", "R2"):
        z = ME["a"][f"{r}|{q}"]; [ci(f"mech.a.{b}.{r}.{q}", z[a], 2, S, 3) for a, b in (("rho_total", "total"), ("rho_without_trial_offset", "nooff"), ("difference", "diff"))]; z = ME["b"][f"{r}|{q}|windows"]; ci(f"mech.land.{r}.{q}", z["spearman_share_rho_17_landmarks"], 2, S, 3)
        for a, b in (("walking", "walk"), ("drop jumps", "dj"), ("squats, sit-to-stand", "squat")): ci(f"mech.share.{b}.{r}.{q}", z["activity"][a]["share"], 3, S); ci(f"mech.rho.{b}.{r}.{q}", z["activity"][a]["rho"], 2, S, 3)
        ci(f"v03.r.{r}.{q}", ME["d"][f"{r}|video|without subject offset"][f"{q} - v0.3"], 2, S, 3)
    z = ME["training"][q]; ci(f"mech.trainshare.{q}", z["share"], 3, S); ci(f"mech.trainrho.{q}", z["rho"], 2, S, 3); ci(f"mech.sharediff.{q}", z["share_video_minus_training"], 2, S, 3); ci(f"mech.rhodiff.{q}", z["rho_training_minus_video"], 2, S, 3)
    ci(f"mech.vshare.{q}", ME["b"][f"R2|{q}|windows"]["share"], 3, S); ci(f"mech.vrho.{q}", ME["b"][f"R2|{q}|windows"]["rho"], 2, S, 3)
    S = "simple_signals.json"
    for a, b in (("root-relative", "rr"), ("Uhlrich", "uhl"), ("joint angles", "ang")):
        z = SI["series"][q][a]
        for c_, d_ in (("ensemble variance", "ens"), ("MC variance", "mc"), ("joint-angle variance", "uang"), ("IK residual", "ik"), ("keypoint speed", "speed")):
            if c_ in z["rho_trial"]: ci(f"sig.{b}.{d_}.{q}", z["rho_trial"][c_], 2, S, 2)
        ci(f"sig.{b}.minusspeed.{q}", z["ensemble_minus"]["keypoint speed"], 2, S); ci(f"sig.{b}.minusik.{q}", z["ensemble_minus"]["IK residual"], 2, S)
ci("advuhl.delta.mean", CL["across"]["mean ABC"]["Uhl: advantage of the ensemble"]["S19 - W"], 2, "claims_server.json", 3)
for q in "ABC": ci(f"v03.r.ideal.{q}", ME["d"]["R1|ideal|without subject offset"][f"{q} - v0.3"], 2, "mechanism.json")
ci("v03.r.own", ME["d"]["R1|video|without subject offset"]["A - B"], 3, "mechanism.json"); m = ME["c"]
for r in ("R1", "R2"): put(f"members.min.{r}", s(min(m[r].values()), 3), "mechanism.json"); put(f"members.max.{r}", s(max(m[r].values()), 3), "mechanism.json")
z = SH["V|W|R1|all15|primary"]; ci("share.R1.all", z["shared_share_corrected"], 3, "configs9/shared_HRNet__2-cameras.json")
for q in "ABC": z = SH[f"I|W|R2|{q}|primary"]; ci(f"share.ideal.{q}", z["shared_share_corrected"], 3, "configs9/shared_HRNet__2-cameras.json")
# nine configurations
T = CF["configs"]; put("cfg.n", str(len(T)), "claims_configs.json"); [put(f"cfg.holds.{b}", str(sum(T[c]["verdict"][a]["holds"] for c in T)), "claims_configs.json") for a, b in (("1", "sel"), ("2", "inf"), ("3 share", "share"), ("3 rho", "rank"))]
put("cfg.holds.nause", str(sum(all(v.values()) for v in AU["verdict"]["nause"].values())), "ause_configs.json"); assert V["cfg.holds.nause"][0] == str(AU["configurations_where_claim2_holds"]["nause"])
r = [T[c][f"{q}|across"]["advantage_S19_minus_W"]["estimate"] for c in T if c != MAIN for q in "ABC"]; put("cfg.inf.min", s(min(r), 2), "claims_configs.json, configurations other than the primary one"); put("cfg.inf.max", s(max(r), 2), "claims_configs.json, configurations other than the primary one")
r = [T[c][f"{q}|W"]["gain50_global_minus_within"]["estimate"] for c in T for q in "ABC"]; put("cfg.sel.min", s(min(r), 2), "claims_configs.json"); put("cfg.sel.max", s(max(r), 2), "claims_configs.json")
r = {(T[c][f"{q}|W"]["gain50_global_minus_within"]["ci_95"][0], c, q) for c in T for q in "ABC"}; assert min(r)[1:] == ("OpenPose_default__5-cameras", "B"); ci("cfg.sel.low", T["OpenPose_default__5-cameras"]["B|W"]["gain50_global_minus_within"], 2, "claims_configs.json")
for k in ("R1", "R2"): r = [T[c]["shared"][q][k]["shared_share_corrected"]["estimate"] for c in T for q in "ABC"]; put(f"cfg.share.min.{k}", s(min(r), 3), "claims_configs.json"); put(f"cfg.share.max.{k}", s(max(r), 3), "claims_configs.json")
z = AU["configs"]["OpenPose_default__5-cameras"]["C"]["nause"]["advantage_S19_minus_W"]; ci("cfg.nause.fail", z, 3, "ause_configs.json"); assert [c for c in T if not all(AU["verdict"]["nause"][c].values())] == ["OpenPose_default__5-cameras"] and [q for q, v in AU["verdict"]["nause"]["OpenPose_default__5-cameras"].items() if not v] == ["C"]
bad = {q for c in T for q in "ABC" if not T[c]["verdict"]["3 rho"][q]}; assert bad == {"B"}
# statements of the text that depend on the sign of an interval
lo, hi = (lambda d: d["ci_95"][0]), (lambda d: d["ci_95"][1]); D = SI["series"]
assert all(lo(CL["across"][q]["RR: advantage of the ensemble"]["S19 - W"]) > 0 for q in "ABC") and all(hi(D[q]["Uhlrich"]["ensemble_minus"]["keypoint speed"]) < 0 for q in "ABC") and [lo(D[q]["root-relative"]["ensemble_minus"]["keypoint speed"]) > 0 for q in "ABC"] == [False, True, False] and [hi(D[q]["joint angles"]["ensemble_minus"]["keypoint speed"]) < 0 for q in "ABC"] == [False, True, False]
assert all(lo(D[q]["root-relative"]["ensemble_minus"]["IK residual"]) > 0 for q in "ABC") and [lo(CL["across"][q]["u_ang - ik, angles"]["W"]) > 0 for q in "ABC"] == [False, False, True] and [lo(D[q]["Uhlrich"]["ensemble_minus"]["IK residual"]) > 0 for q in "ABC"] == [False, True, False]
X = {q: CL["across"][q]["RR: advantage of the ensemble"] for q in "ABC"}; assert [(lo(X[q]["S19"]) > 0, lo(X[q]["W"]) > 0, hi(X[q]["W"]) < 0) for q in "ABC"] == [(False, False, False), (True, True, False), (True, False, True)]
assert [lo(CL["cells"][f"{q}|W"]["gain50 Uhl, u_t"]["global_minus_within"]) > 0 for q in "ABC"] == [False, True, True] and not any(lo(CL["cells"][f"{q}|W"]["gain50 ang, u_t"]["global_minus_within"]) > 0 for q in "ABC") and not any(ME["conditions"][q]["a"] or ME["conditions"][q]["b2"] for q in "ABC") and [ME["conditions"][q]["b1"] for q in "ABC"] == [False, True, True] and all(ME["conditions"][q]["b3"] for q in "ABC")
if __name__ == "__main__":
    L = ["% GENERATED by make_numbers.py: do not edit. Source of each number after the %.", r"\makeatletter\newcommand{\val}[1]{\@ifundefined{v@#1}{\PackageError{numbers}{undefined number: #1}{}}{\csname v@#1\endcsname}}\makeatother"]
    L += [rf"\expandafter\def\csname v@{k}\endcsname{{{v}}}% {src}" for k, (v, src) in V.items()]; open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "numbers.tex"), "w").write("\n".join(L) + "\n"); print(len(V), "numbers")
