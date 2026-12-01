"""Run OpenSim IK with the released OpenCap LabValidation setup on any marker TRC.

Uses, for each trial, the subject's scaled model and the trial's *_setup_ik.xml from
OpenSimData/Video/<det>/<cams>/ (same marker tasks, weights and time range); only the model
path, marker file, output paths and (optionally) the time range are replaced.
Run with the `opensim` conda env:
  ~/anaconda3/envs/opensim/bin/python opencap_eval/ik_run.py --trc-dir DIR --out-dir OUT [--released]
DIR/<subject>/<trial>.trc ; --released uses the released *_videoAndMocap.trc (pipeline check).
Outputs OUT/<subject>/<trial>_ik_marker_errors.sto, _ik_model_marker_locations.sto, .mot
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lib.paths import LABVALIDATION_DIR as DATA  # noqa: E402
MODEL = "LaiArnoldModified2017_poly_withArms_weldHand_scaled.osim"


def run_one(job):
    import opensim as osim
    subj, trial, trc, out, det, cams = job
    trc, out = os.path.abspath(trc), os.path.abspath(out)
    base = os.path.join(DATA, subj, "OpenSimData", "Video", det, cams)
    setup = os.path.join(base, "IK", f"{trial}_setup_ik.xml")
    os.makedirs(out, exist_ok=True)
    try:
        osim.Logger.setLevelString("error")
        tool = osim.InverseKinematicsTool(setup)
        model = osim.Model(os.path.join(base, "Model", MODEL))
        model.initSystem()
        tool.setModel(model)
        tool.set_model_file(os.path.join(base, "Model", MODEL))
        tool.setMarkerDataFileName(trc)
        t0, t1 = tool.getStartTime(), tool.getEndTime()
        md = osim.MarkerData(trc)
        t0, t1 = max(t0, md.getStartFrameTime()), min(t1, md.getLastFrameTime())
        tool.setStartTime(t0)
        tool.setEndTime(t1)
        tool.setResultsDir(out)
        tool.setOutputMotionFileName(os.path.join(out, f"{trial}.mot"))
        tool.set_report_errors(True)
        tool.set_report_marker_locations(True)
        tool.setName(trial)
        tool.run()
        return subj, trial, "ok"
    except Exception as e:  # noqa: BLE001
        return subj, trial, f"FAILED: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trc-dir")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--released", action="store_true")
    ap.add_argument("--det", default="HRNet")
    ap.add_argument("--cams", default="2-cameras")
    ap.add_argument("--only", nargs="*", default=None, help="subject/trial filters")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    jobs = []
    for subj in sorted(s for s in os.listdir(DATA) if s.startswith("subject")):
        ikdir = os.path.join(DATA, subj, "OpenSimData", "Video", a.det, a.cams, "IK")
        for f in sorted(os.listdir(ikdir)):
            if not f.endswith("_setup_ik.xml"):
                continue
            trial = f[:-len("_setup_ik.xml")]
            if a.only and f"{subj}/{trial}" not in a.only:
                continue
            trc = (os.path.join(DATA, subj, "MarkerData", "Video", a.det, a.cams, f"{trial}_videoAndMocap.trc")
                   if a.released else os.path.join(a.trc_dir, subj, f"{trial}.trc"))
            if not os.path.exists(trc):
                continue
            out = os.path.join(a.out_dir, subj)
            if os.path.exists(os.path.join(out, f"{trial}_ik_marker_errors.sto")):
                continue
            jobs.append((subj, trial, trc, out, a.det, a.cams))
    print(f"{len(jobs)} IK jobs", flush=True)
    bad = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for subj, trial, msg in ex.map(run_one, jobs):
            if msg != "ok":
                bad += 1
                print(subj, trial, msg, flush=True)
    print(f"done, {bad} failed", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
