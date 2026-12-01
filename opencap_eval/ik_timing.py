"""Wall-clock time of OpenSim IK (released model and setup, hybrid markers, 60 Hz) on 24 random trials, one thread.
Usage: OMP_NUM_THREADS=1 ~/anaconda3/envs/opensim/bin/python opencap_eval/ik_timing.py outputs/opencap_joint_angles
(writes ik_timing.json and scratch .mot files into <dir>/iktime)."""
import os, sys, time, glob, random, json
import opensim as osim
sys.path.insert(0, os.getcwd())
from opencap_eval.ik_run import DATA, MODEL
S = sys.argv[1]
osim.Logger.setLevelString("error")
trcs = sorted(glob.glob("outputs/opencap_ik_model/trc/hyb_en/*/*.trc"))
random.seed(0); pick = random.sample(trcs, 24)
rows = []
for trc in pick:
    subj, trial = trc.split("/")[-2], os.path.basename(trc)[:-4]
    base = os.path.join(DATA, subj, "OpenSimData", "Video", "HRNet", "2-cameras")
    tool = osim.InverseKinematicsTool(os.path.join(base, "IK", f"{trial}_setup_ik.xml"))
    t_load = time.perf_counter()
    model = osim.Model(os.path.join(base, "Model", MODEL)); model.initSystem()
    t_load = time.perf_counter() - t_load
    tool.setModel(model); tool.setMarkerDataFileName(os.path.abspath(trc))
    md = osim.MarkerData(os.path.abspath(trc))
    t0, t1 = max(tool.getStartTime(), md.getStartFrameTime()), min(tool.getEndTime(), md.getLastFrameTime())
    tool.setStartTime(t0); tool.setEndTime(t1)
    out = os.path.join(S, "iktime"); os.makedirs(out, exist_ok=True)
    tool.setResultsDir(out); tool.setOutputMotionFileName(os.path.join(out, f"{subj}_{trial}.mot"))
    tool.set_report_errors(False); tool.set_report_marker_locations(False)
    t = time.perf_counter(); tool.run(); t = time.perf_counter() - t
    nfr = int(round((t1 - t0) * 60)) + 1
    rows.append(dict(trial=f"{subj}/{trial}", frames=nfr, ik_s=t, load_s=t_load))
    print(rows[-1], flush=True)
tot_f = sum(r["frames"] for r in rows); tot_t = sum(r["ik_s"] for r in rows)
print("ms_per_frame", 1000 * tot_t / tot_f, "mean_trial_s", tot_t / len(rows), "mean_frames", tot_f / len(rows), "mean_load_s", sum(r["load_s"] for r in rows) / len(rows))
json.dump(dict(rows=rows, ms_per_frame=1000 * tot_t / tot_f), open(os.path.join(S, "ik_timing.json"), "w"), indent=1)
