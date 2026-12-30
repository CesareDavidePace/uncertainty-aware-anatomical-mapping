"""Clips and subjects of the training corpus used by the corrected networks (seeds 43-57), for the server. Output: corpus_counts.json.
Same filter as lib/data/amass/amass_data_module.py: every h5_*_60_openpose folder, clips with scale factor 1.0, subjects of the split file (training_0, validation_0, test). Reads infoData.npy only, not the clips.
Controls: the 15 configurations read the data in the same way; the split file is the one of split_error.json; validation, test and subject counts agree with the existing results; the clip counts agree with the log of every network.
Usage: see reproduce/2_training_domain.sh"""
import argparse, glob, hashlib, json, os, re
import numpy as np, yaml
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")); O = ROOT + "/outputs/uncertainty_eval"; SEEDS = range(43, 58); SPLITS = dict(train="training_0", val="validation_0", test="test")


def count(data, split):
    out = {}
    for d in sorted(glob.glob(data + "/h5_*_60_openpose")):
        n = os.path.basename(d)[3:-12]
        if n not in split or not os.path.exists(d + "/infoData.npy") or not os.path.exists(d + "/time_sequences.h5"): print("not used:", n); continue
        I = np.load(d + "/infoData.npy", allow_pickle=True); I = I.item() if isinstance(I, np.ndarray) else I; sf, sub = np.asarray(I["scalefactors"]).ravel(), np.asarray(I["subjects"]).ravel(); assert len(sf) == len(sub), n
        keep = sub[sf == 1.0]; r = out[n] = dict(clips_all_scale_factors=len(sf), clips_scale_1=len(keep)); seen = []
        for k, q in SPLITS.items(): ids = np.unique(np.asarray(split[n].get(q, [])).ravel()); m = np.isin(keep, ids); u = np.unique(keep[m]).tolist(); seen += u; r[k] = dict(clips=int(m.sum()), subjects=len(u), subjects_listed_without_clips=len(ids) - len(u))
        assert len(seen) == len(set(seen)), f"{n}: a subject in two splits"; r["clips_in_no_split"] = len(keep) - sum(r[k]["clips"] for k in SPLITS)
    return out


def from_logs(folder):
    """{seed: [{train, val, test}, ...]}: 'Final dataset splits' printed by the data module, all the logs of the seed"""
    out = {}
    for s in SEEDS:
        out[s] = []
        for p in sorted(glob.glob(f"{folder}/lstm_s{s}_*.out")):
            m = re.search(r"Final dataset splits:\s*Train: (\d+) sequences\s*Val: (\d+) sequences\s*Test: (\d+) sequences", open(p, errors="ignore").read())
            if m: out[s].append(dict(zip(SPLITS, map(int, m.groups()))))
    return out


def main():
    a = argparse.ArgumentParser(); a.add_argument("--data-dir", required=True); a.add_argument("--split-file"); a.add_argument("--logs", default=ROOT + "/logs"); a.add_argument("--out", default=O + "/corpus_counts.json"); a = a.parse_args(); c = {}
    cfg = [yaml.safe_load(open(f"{ROOT}/configs/lstm_s{s}.yaml")) for s in SEEDS]; c["configurations_read_data_alike"] = all(not x.get("datasets_to_use") and not x.get("split_file") and x["label_order"] == "canonical" and x["data_root"] == cfg[0]["data_root"] for x in cfg)
    d = a.data_dir.rstrip("/"); sp = a.split_file or next(p for p in (d + "/subjectSplit_curated.npy", os.path.dirname(d) + "/subjectSplit_curated.npy") if os.path.exists(p)); D = count(d, np.load(sp, allow_pickle=True).item()); T = {k: {q: sum(x[k][q] for x in D.values()) for q in ("clips", "subjects")} for k in SPLITS}
    S = json.load(open(O + "/split_error.json")); c["split_file_as_in_split_error"] = hashlib.sha1(open(sp, "rb").read()).hexdigest() == S["meta"]["split_sha1"]; c["datasets_as_in_split_error"] = len(D) == S["meta"]["datasets"]; r = S["results"]
    c["subjects_as_in_split_error"] = all(T[k]["subjects"] == r[f"A|frames_30_59|{k}"]["n_subjects"] for k in SPLITS); c["test_clips_as_in_split_error"] = T["test"]["clips"] == r["A|frames_30_59|test"]["n_clips"]
    G = from_logs(a.logs); n = {k: T[k]["clips"] for k in SPLITS}; found = [s for s in SEEDS if G[s]]; c["clips_as_in_logs"] = (all(x == n for s in found for x in G[s]) if found else None)
    out = dict(meta=dict(filter="scale factor 1.0; subjects of the split file; clips of 60 frames", subject="dataset-subject identifier", networks_with_log=len(found), networks_without_log=[s for s in SEEDS if s not in found]), controls=c, total=T, all_splits=dict(clips=sum(n.values()), subjects=sum(T[k]["subjects"] for k in SPLITS)), per_dataset=D, logs={str(s): G[s] for s in SEEDS})
    json.dump(out, open(a.out, "w"), indent=1); print(json.dumps(dict(controls=c, total=T, all_splits=out["all_splits"], networks_with_log=len(found)), indent=1))
    if not all(v is True for v in c.values()): raise SystemExit("ATTENTION: at least one control is not confirmed (see controls); the file was written")


if __name__ == "__main__": main()
