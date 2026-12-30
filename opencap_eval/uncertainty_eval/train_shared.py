"""Part III.1b, training domain: shared share and rho per clip on the test split (subjects never seen), scale factor 1.0, positions 19-59 of the 60-frame clip, 17 landmarks, targets of the training corpus.
Same clips and same input processing as split_error.py. Usage: train_shared.py DATA_DIR. Output: cache/train_shared.npz (one row per clip; read by mechanism.py)."""
import glob, os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[_v] = "1"
from concurrent.futures import ProcessPoolExecutor
import h5py, numpy as np, torch
from scipy.stats import spearmanr
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")); sys.path.insert(0, ROOT); DATA = sys.argv[1]; K0 = 19
I17 = [0, 1, 2, 3, 4, 11, 6, 13, 8, 15, 9, 17, 10, 16, 18, 19, 20]


def job(a):
    from opencap_eval.run_inference import load_model
    from opencap_eval.common import LOWER_EXACT_IDX as L
    d, pick, sub = a; torch.set_num_threads(1); torch.backends.mkldnn.set_flags(False); assert sorted(L) == sorted(I17)
    with h5py.File(d + "/time_sequences.h5", "r") as f: x, y = f["data"]["features"][pick].astype(float), f["data"]["labels"][pick].astype(float)
    K = x[:, :, :-2].reshape(len(x), 60, -1, 3); K = K - K[:, :, 5:6]; K = np.concatenate([K, np.zeros((len(K), 60, 20 - K.shape[2], 3))], 2).astype(np.float32); c = lambda Y: Y - Y[:, :, :2].mean(2, keepdims=True)
    T = c(y.reshape(len(y), 60, -1, 3)[:, :, :21])[:, K0:, L]; P = []
    for s in range(43, 58):
        with torch.no_grad(): z = load_model(f"{ROOT}/checkpoints/lstm_s{s}.ckpt", "cpu")(torch.from_numpy(K))
        P.append(c((z[0] if isinstance(z, (tuple, list)) else z).numpy().astype(float))[:, K0:, L])
    P = np.stack(P); o = {}
    for n, i in dict(A=0, B=5, C=10).items():
        m = P[i:i + 5]; mu, v = m.mean(0), m.var(0); e = mu - T; u, er = v.mean((2, 3)), np.linalg.norm(e, axis=3).mean(2)
        o[n] = np.c_[((m - T) ** 2).mean(0).sum(3).mean((1, 2)), (e ** 2).sum(3).mean((1, 2)), v.sum(3).mean((1, 2)), [spearmanr(p, q).correlation for p, q in zip(u, er)], er.mean(1) * 1000]
    return sub, o


def main():
    S = np.load(next(p for p in (DATA + "/subjectSplit_curated.npy", os.path.dirname(os.path.normpath(DATA)) + "/subjectSplit_curated.npy") if os.path.exists(p)), allow_pickle=True).item(); J = []
    for d in sorted(glob.glob(DATA + "/h5_*_60_openpose")):
        n = os.path.basename(d)[3:-12]
        if n not in S: continue
        I = np.load(d + "/infoData.npy", allow_pickle=True); I = I.item() if isinstance(I, np.ndarray) else I; sf, sb = np.asarray(I["scalefactors"]).ravel(), np.asarray(I["subjects"]).ravel()
        i = np.flatnonzero((sf == 1.0) & np.isin(sb, np.asarray(S[n].get("test", [])).ravel())); J += [(d, i[k:k + 256], [f"{n}:{q}" for q in sb[i[k:k + 256]]]) for k in range(0, len(i), 256)]
    print(len(J), "jobs", sum(len(j[1]) for j in J), "clips", flush=True)
    with ProcessPoolExecutor(int(os.environ.get("W", 10))) as ex: R = list(ex.map(job, J))
    np.savez(ROOT + "/outputs/uncertainty_eval/cache/train_shared.npz", subject=np.concatenate([r[0] for r in R]), **{n: np.concatenate([r[1][n] for r in R]) for n in "ABC"})


if __name__ == "__main__": main()
