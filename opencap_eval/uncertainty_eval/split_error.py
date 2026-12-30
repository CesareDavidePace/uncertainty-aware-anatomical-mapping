"""Part II.4. Error on the training corpus by split (17 landmarks, root-relative, mm), for the server. TEST = subjects never seen in training: all clips. TRAIN and VALIDATION, for comparison: up to --max-clips
random clips per subject. Scale factor 1.0, as in training. Frames 30-59 of the clip (the 13.7 mm of the oracle test) and all frames.
Networks: series A 43-47, B 48-52, C 53-57 (checkpoints/), OpenCap v0.3 if --v03 is given (its authors' split has the same file; that they used it for v0.3 is assumed, not verified).
Needs only lib/ and the checkpoints. CPU. Usage: see reproduce/2_training_domain.sh. Output: split_error.json"""
import argparse, glob, hashlib, json, os, sys, time
ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", required=True); ap.add_argument("--split-file"); ap.add_argument("--v03"); ap.add_argument("--max-clips", type=int, default=10); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--series", nargs="+", default=["A", "B", "C"]); ap.add_argument("--out", required=True); a = ap.parse_args()
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[v] = str(a.threads)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from concurrent.futures import ProcessPoolExecutor
import h5py, numpy as np, torch
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")); sys.path.insert(0, ROOT)
NETS = dict(A=("checkpoints", range(43, 48)), B=("checkpoints", range(48, 53)), C=("checkpoints", range(53, 58)))
BODY = ["r.ASIS", "L.ASIS", "r.PSIS", "L.PSIS", "r_knee", "r_mknee", "r_ankle", "r_mankle", "r_toe", "r_5meta", "r_calc", "L_knee", "L_mknee", "L_ankle", "L_mankle", "L_toe", "L_calc", "L_5meta", "r_shoulder", "L_shoulder", "C7"]   # first 21 labels of every dataset = first 21 network outputs
I17 = [0, 1, 2, 3, 4, 11, 6, 13, 8, 15, 9, 17, 10, 16, 18, 19, 20]; BODY_IN = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]   # 15 inputs of the v0.3 body model


def ckpt(n, s):
    """published networks: on the server they are listed in final_models.json"""
    p = f"{ROOT}/{NETS[n][0]}/lstm_s{s}.ckpt"; j = ROOT + "/outputs/revision2_final/final_models.json"
    if n == "pub" and not os.path.exists(p) and os.path.exists(j): p = ROOT + "/" + next(m["ckpts"][0] for m in json.load(open(j)) if m["name"] == f"lstm_mc_canon_s{s}")
    return p


def centre(Y): return Y - Y[:, :, :2].mean(2, keepdims=True)


class V03:
    """OpenCap v0.3 body model (Keras weights in torch, float64); original preprocessing"""
    def __init__(self, d):
        cfg = json.load(open(d + "/model.json"))["config"]["layers"]; f = h5py.File(d + "/weights.h5", "r"); self.L = []; self.m, self.s = (np.load(f"{d}/{n}.npy", allow_pickle=True).astype(float) for n in ("mean", "std"))
        for l in cfg:
            if l["class_name"] == "InputLayer": continue
            w = {}; f[l["config"]["name"]].visititems(lambda n, o: w.__setitem__(n.split("/")[-1], torch.tensor(np.array(o), dtype=torch.float64)) if hasattr(o, "shape") else None); k, b = w["kernel:0"], w["bias:0"]
            if l["class_name"] == "LSTM":
                m = torch.nn.LSTM(k.shape[0], k.shape[1] // 4, batch_first=True).double(); m.load_state_dict(dict(weight_ih_l0=k.T, weight_hh_l0=w["recurrent_kernel:0"].T, bias_ih_l0=b, bias_hh_l0=0 * b)); self.L.append(lambda x, m=m: m(x)[0])
            else: self.L.append(lambda x, k=k, b=b: x @ k + b)

    def __call__(self, K, hw):
        h = hw[:, :1, None, None]; X = (K[:, :, BODY_IN] / h).reshape(len(K), 60, -1); x = torch.tensor((np.concatenate([X, np.repeat(hw[:, None], 60, 1)], 2) - self.m) / self.s)
        with torch.no_grad():
            for l in self.L: x = l(x)
        return x.numpy().reshape(len(K), 60, -1, 3)[:, :, :21] * h


def dataset(job):
    d, split = job; torch.set_num_threads(a.threads); torch.backends.mkldnn.set_flags(False); t0 = time.time(); name = os.path.basename(d)[3:-12]
    I = np.load(d + "/infoData.npy", allow_pickle=True); I = I.item() if isinstance(I, np.ndarray) else I; sf, sub = np.asarray(I["scalefactors"]).ravel(), np.asarray(I["subjects"]).ravel(); rng = np.random.default_rng(0); pick, lab = [], []
    for k, s in split[name].items():
        for q in sorted(set(np.asarray(s).ravel().tolist())):
            i = np.flatnonzero((sf == 1.0) & (sub == q)); i = i if k == "test" else rng.permutation(i)[:a.max_clips]; pick += i.tolist(); lab += [(k, f"{name}:{q}")] * len(i)
    if not pick: return []
    o = np.argsort(pick); pick = np.array(pick)[o]; lab = [lab[j] for j in o]; assert len(set(pick.tolist())) == len(pick), "a clip in two splits"
    with h5py.File(d + "/time_sequences.h5", "r") as f: g = f["data"]; get = lambda n: np.concatenate([g[n][pick[j:j + 512]] for j in range(0, len(pick), 512)]); x, y = get("features").astype(float), get("labels").astype(float)
    hw = x[:, 0, -2:]; K = x[:, :, :-2].reshape(len(x), 60, -1, 3); K = K - K[:, :, 5:6]; K = np.concatenate([K, np.zeros((len(K), 60, 20 - K.shape[2], 3))], 2); T = centre(y.reshape(len(y), 60, -1, 3)[:, :, :21])[:, :, I17]; R = {}
    from opencap_eval.run_inference import load_model
    for n in a.series:
        P = 0
        for s in NETS[n][1]:
            net = load_model(ckpt(n, s), "cpu"); q = []
            with torch.no_grad():
                for j in range(0, len(K), 256): z = net(torch.from_numpy(K[j:j + 256].astype(np.float32))); q.append((z[0] if isinstance(z, (tuple, list)) else z)[:, :, :21].numpy())
            P = P + np.concatenate(q).astype(float) / 5
        R[n] = P
    if a.v03: net = V03(a.v03); R["v0.3"] = np.concatenate([net(K[j:j + 256], hw[j:j + 256]) for j in range(0, len(K), 256)])
    E = {n: np.linalg.norm(centre(P)[:, :, I17] - T, axis=3).mean(2) * 1000 for n, P in R.items()}; print(name, len(pick), "clips", {k: sum(l[0] == k for l in lab) for k in split[name]}, f"{time.time() - t0:.0f} s", flush=True)
    return [(k, name, s, {n: (float(e[j, 30:].mean()), float(e[j].mean())) for n, e in E.items()}) for j, (k, s) in enumerate(lab)]


def main():
    miss = [ckpt(n, s) for n in a.series for s in NETS[n][1] if not os.path.exists(ckpt(n, s))]; assert not miss, f"missing checkpoints: {miss}"
    sp = a.split_file or next(p for p in (os.path.join(a.data_dir, "subjectSplit_curated.npy"), os.path.join(os.path.dirname(os.path.normpath(a.data_dir)), "subjectSplit_curated.npy")) if os.path.exists(p)); S = np.load(sp, allow_pickle=True).item()
    split = {d: dict(train=v.get("training_0", []), val=v.get("validation_0", []), test=v.get("test", [])) for d, v in S.items()}; D = [d for d in sorted(glob.glob(a.data_dir + "/h5_*_60_openpose")) if os.path.basename(d)[3:-12] in split]; D.sort(key=lambda d: -os.path.getsize(d + "/time_sequences.h5"))
    with ProcessPoolExecutor(a.workers) as ex: rows = [r for q in ex.map(dataset, [(d, split) for d in D]) for r in q]
    out = dict(meta=dict(split_sha1=hashlib.sha1(open(sp, "rb").read()).hexdigest(), datasets=len(D), max_clips_per_train_subject=a.max_clips, n_boot=2000, seed=20260727, note="ci: bootstrap over subjects; mean over subjects of the mean of their clips"), results={})
    for n in rows[0][3]:
        for w, c in (("frames_30_59", 0), ("all_frames", 1)):
            for k in ("test", "val", "train"):
                r = [(x[1], x[2], x[3][n][c]) for x in rows if x[0] == k]
                if not r: continue
                sb = sorted({x[1] for x in r}); v = np.array([np.mean([x[2] for x in r if x[1] == s]) for s in sb]); b = np.random.default_rng(20260727).integers(0, len(v), (2000, len(v))); dn = np.array([s.split(":")[0] for s in sb]); pd = {d: float(v[dn == d].mean()) for d in np.unique(dn)}
                out["results"][f"{n}|{w}|{k}"] = dict(estimate=float(v.mean()), ci_95=[float(q) for q in np.percentile(v[b].mean(1), [2.5, 97.5])], mean_over_clips=float(np.mean([x[2] for x in r])), mean_over_datasets=float(np.mean(list(pd.values()))), n_subjects=len(sb), n_clips=len(r), per_dataset=pd)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); json.dump(out, open(a.out, "w"), indent=1); [print(f"{k:24s} {q['estimate']:.2f} [{q['ci_95'][0]:.2f}, {q['ci_95'][1]:.2f}] clips {q['mean_over_clips']:.2f} datasets {q['mean_over_datasets']:.2f} ({q['n_subjects']} subjects, {q['n_clips']} clips)") for k, q in out["results"].items()]


if __name__ == "__main__": main()
