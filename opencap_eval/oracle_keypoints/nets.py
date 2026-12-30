"""The networks of the oracle test. predict(name, K, height, mass): K (T,20,3) absolute keypoints in m -> 43 landmarks centred on their mid-ASIS (m)."""
import json, os
import numpy as np, torch, h5py
from ideal import AUGMENTER_NAMES, INPUT_KEYPOINTS, OUT, ROOT
from opencap_eval.run_inference import load_model
torch.set_num_threads(1); torch.backends.mkldnn.set_flags(False)   # oneDNN fails here ('could not create a primitive')
SERIES = dict(A=("checkpoints", range(43, 48)), B=("checkpoints", range(48, 53)), C=("checkpoints", range(53, 58)))
L1 = ["C7", "r_shoulder", "L_shoulder", "r.ASIS", "L.ASIS", "r.PSIS", "L.PSIS", "r_knee", "L_knee", "r_mknee", "L_mknee", "r_ankle", "L_ankle", "r_mankle", "L_mankle", "r_calc", "L_calc", "r_toe", "L_toe", "r_5meta", "L_5meta",
      "r_thigh1", "r_thigh2", "r_thigh3", "L_thigh1", "L_thigh2", "L_thigh3", "r_sh1", "r_sh2", "r_sh3", "L_sh1", "L_sh2", "L_sh3", "RHJC", "LHJC"]
L2 = ["r.ASIS", "L.ASIS", "r.PSIS", "L.PSIS", "r_knee", "r_mknee", "r_ankle", "r_mankle", "r_toe", "r_5meta", "r_calc", "L_knee", "L_mknee", "L_ankle", "L_mankle", "L_toe", "L_calc", "L_5meta", "r_shoulder", "L_shoulder", "C7",
      "r_thigh1", "r_thigh2", "r_thigh3", "L_thigh1", "L_thigh2", "L_thigh3", "r_sh1", "r_sh2", "r_sh3", "L_sh1", "L_sh2", "L_sh3", "RHJC", "LHJC"]
U1 = ["r_lelbow", "L_lelbow", "r_melbow", "L_melbow", "r_lwrist", "L_lwrist", "r_mwrist", "L_mwrist"]; U2 = ["r_lelbow", "r_melbow", "r_lwrist", "r_mwrist", "L_lelbow", "L_melbow", "L_lwrist", "L_mwrist"]
FL = ["Neck", "RShoulder", "LShoulder", "RHip", "LHip", "RKnee", "LKnee", "RAnkle", "LAnkle", "RHeel", "LHeel", "RSmallToe", "LSmallToe", "RBigToe", "LBigToe"]; FU = ["Neck", "RShoulder", "LShoulder", "RElbow", "LElbow", "RWrist", "LWrist"]
centre = lambda Y: Y - Y[:, :2].mean(1, keepdims=True)
_C = {}


def windows(T):
    """[(start, length, [frames kept])]: windows of 60, step 30, last one anchored to the end; second half kept, first 30 frames from the first window; under 60 frames one shorter sequence"""
    if T <= 60: return [(0, T, np.arange(T))]
    s = list(range(0, T - 59, 30)); s += [T - 60] if s[-1] != T - 60 else []; o, done = [], 0
    for a in s: o.append((a, 60, np.arange(0 if a == 0 else max(done, a + 30), a + 60))); done = a + 60
    return o


class KerasLSTM:
    def __init__(self, d):
        d = os.path.join(OUT, "cache/opencap_lstm", d); cfg = json.load(open(d + "/model.json"))["config"]["layers"]; f = h5py.File(d + "/weights.h5"); self.L = []
        for l in cfg:
            if l["class_name"] == "InputLayer": continue
            w = {}; f[l["config"]["name"]].visititems(lambda n, o: w.__setitem__(n.split("/")[-1], torch.tensor(np.array(o), dtype=torch.float64)) if hasattr(o, "shape") else None)
            k, b = w["kernel:0"], w["bias:0"]
            if l["class_name"] == "LSTM":                              # keras gates i, f, c, o = torch order i, f, g, o; keras has one bias
                m = torch.nn.LSTM(k.shape[0], k.shape[1] // 4, batch_first=True).double(); s = dict(weight_ih_l0=k.T, weight_hh_l0=w["recurrent_kernel:0"].T, bias_ih_l0=b, bias_hh_l0=0 * b); m.load_state_dict(s); self.L.append(lambda x, m=m: m(x)[0])
            else:
                assert l["config"]["layer"]["config"]["activation"] == "linear"; self.L.append(lambda x, k=k, b=b: x @ k + b)
        self.m, self.s = np.load(d + "/mean.npy", allow_pickle=True).astype(float), np.load(d + "/std.npy", allow_pickle=True).astype(float)

    def __call__(self, x):
        x = torch.tensor((x - self.m) / self.s)                       # (N, T, features)
        with torch.no_grad():
            for l in self.L: x = l(x)
        return x.numpy()


def opencap(v, K, h, m):
    """K (N,T,20,3): absolute markers in m, order AUGMENTER_NAMES; original preprocessing (centre midHip, / height, height and mass appended, mean and SD), whole interval in one sequence"""
    if v not in _C: _C[v] = [KerasLSTM(v + "_lower"), KerasLSTM(v + "_upper")]
    N, T = K.shape[:2]; c = K[:, :, INPUT_KEYPOINTS.index("midHip")][:, :, None]; o = {}
    for net, fn, rn in zip(_C[v], (FL, FU), (L2, U2) if v == "v0.3" else (L1, U1)):
        X = (K[:, :, [INPUT_KEYPOINTS.index(n) for n in fn]] - c) / h; X = np.concatenate([X.reshape(N, T, -1), np.full((N, T, 1), h), np.full((N, T, 1), m)], 2)
        Y = net(X).reshape(N, T, -1, 3) * h + c; o.update({n: Y[:, :, i] for i, n in enumerate(rn)})
    return np.stack([o[n.replace("_study", "")] for n in AUGMENTER_NAMES], 2)


def predict_many(name, K, h, m):
    """K (N,T,20,3) -> (N,T,43,3), centred on the predicted mid-ASIS"""
    N, T = K.shape[:2]
    if name[0] == "v": o = opencap(name, K, h, m)
    else:
        if name not in _C: _C[name] = [load_model(os.path.join(ROOT, SERIES[name][0], f"lstm_s{s}.ckpt"), "cpu") for s in SERIES[name][1]]
        X = (K - K[:, :, 5:6]).astype(np.float32); W = windows(T); x = torch.from_numpy(np.concatenate([X[:, a:a + n] for a, n, _ in W])); P = 0
        with torch.no_grad():
            for net in _C[name]:
                y = net(x); P = P + (y[0] if isinstance(y, (tuple, list)) else y).numpy().astype(float)
        P = (P / len(_C[name])).reshape(len(W), N, -1, 43, 3); o = np.empty((N, T, 43, 3))
        for (a, _, k), p in zip(W, P): o[:, k] = p[:, k - a]
    return o - o[:, :, :2].mean(2, keepdims=True)


predict = lambda name, K, h, m: predict_many(name, K[None], h, m)[0]
