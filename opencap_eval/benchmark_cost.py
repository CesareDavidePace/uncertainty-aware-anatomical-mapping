"""Computational cost of the uncertainty estimators on CPU (and MPS if available):
time per frame and memory for MC dropout (M = 10, 20, 50) vs deep ensemble (5 members),
on real OpenCap input windows (HRNet, 2 cameras), batch sizes as in run_inference.py.
Usage: python opencap_eval/benchmark_cost.py
"""
import json
import os
import platform
import resource
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from opencap_eval.run_inference import build_windows, load_model, predict_ensemble, predict_mc  # noqa: E402
from opencap_eval.common import DATA_ROOT_DEFAULT  # noqa: E402

from lib.paths import ckpt  # noqa: E402
CK = {s: ckpt(s) for s in range(42, 48)}
N_WIN = 400  # 24,000 frames
REPS = 3


def timeit(fn):
    fn()  # warm-up
    ts = []
    for _ in range(REPS):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts))


def main():
    torch.set_num_threads(int(os.environ.get("BENCH_THREADS", "4")))
    X, _, _ = build_windows(DATA_ROOT_DEFAULT, "HRNet", "2-cameras")
    X = X[:N_WIN]
    nf = X.shape[0] * X.shape[1]
    res = dict(platform=platform.platform(), processor=platform.processor(), torch=torch.__version__,
               threads=torch.get_num_threads(), n_windows=int(len(X)), n_frames=int(nf))
    for dev in ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []):
        d = torch.device(dev)
        mc = load_model(os.path.join(ROOT, CK[42]), d)
        ens = [load_model(os.path.join(ROOT, CK[s]), d) for s in range(43, 48)]
        n_par = sum(p.numel() for p in mc.parameters())
        r = dict(params_per_network=int(n_par), weights_mb_per_network=float(n_par * 4 / 2 ** 20))
        r["single_pass_ms_per_frame"] = timeit(lambda: predict_ensemble([mc], X, d)) / nf * 1e3
        for M in (10, 20, 50):
            r[f"mc_M{M}_ms_per_frame"] = timeit(lambda: predict_mc(mc, X, d, M=M)) / nf * 1e3
        r["ensemble5_ms_per_frame"] = timeit(lambda: predict_ensemble(ens, X, d)) / nf * 1e3
        r["ensemble5_weights_mb"] = 5 * r["weights_mb_per_network"]
        res[dev] = r
        print(dev, {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
    res["peak_rss_mb_process"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20  # macOS: bytes
    os.makedirs(os.path.join(ROOT, "outputs/benchmark_cost"), exist_ok=True)
    json.dump(res, open(os.path.join(ROOT, "outputs/benchmark_cost/benchmark_cost.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
