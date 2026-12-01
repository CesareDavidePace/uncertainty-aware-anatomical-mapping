"""Subject-cluster bootstrap for frame-wise reliability summaries.

The saved frame-wise arrays follow the test-loader clip order. This script
reconstructs the corresponding dataset--subject identifiers from the processed
AMASS metadata, resamples those identifiers as clusters, and reports percentile
intervals for MPJPE, nAUSE, and Risk@10%.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path

import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.paths import ENHANCER_DATA_DIR, split_file as default_split_file  # noqa: E402


def _test_groups(data_root: Path, split_file: Path) -> np.ndarray:
    split = np.load(split_file, allow_pickle=True).item()
    groups: list[str] = []

    # Preserve the same os.listdir order used by AMASSDataModule.
    dataset_dirs = [
        name
        for name in os.listdir(data_root)
        if name.startswith("h5_") and name.endswith("_60_openpose")
    ]
    for directory in dataset_dirs:
        dataset = directory[3:-12]
        info_path = data_root / directory / "infoData.npy"
        if dataset not in split or not info_path.exists():
            continue

        raw_info = np.load(info_path, allow_pickle=True)
        info = raw_info.item() if isinstance(raw_info, np.ndarray) else raw_info
        keep = np.flatnonzero(info["scalefactors"] == 1.0)
        subjects = info["subjects"][keep]
        test_subjects = set(split[dataset].get("test", []))
        selected = subjects[np.isin(subjects, list(test_subjects))]
        groups.extend(f"{dataset}:{subject}" for subject in selected)

    return np.asarray(groups)


def _metrics(uncertainty: np.ndarray, error: np.ndarray) -> dict[str, float]:
    uncertainty = uncertainty.reshape(-1)
    error = error.reshape(-1)
    n = error.size
    baseline = float(error.mean())

    uncertainty_order = np.argsort(uncertainty)
    error_order = np.argsort(error)
    uncertainty_cumsum = np.cumsum(error[uncertainty_order], dtype=np.float64)
    oracle_cumsum = np.cumsum(error[error_order], dtype=np.float64)

    alphas = np.linspace(0.0, 0.99, 100)
    retained = np.maximum(1, n - np.rint(alphas * n).astype(np.int64))
    model_curve = uncertainty_cumsum[retained - 1] / retained / baseline
    oracle_curve = oracle_cumsum[retained - 1] / retained / baseline

    ause = float(np.trapz(model_curve - oracle_curve, alphas))
    ause_random = float(np.trapz(1.0 - oracle_curve, alphas))
    n_at_ten = max(1, round(0.1 * n))

    return {
        "mpjpe_mm": baseline,
        "nause": ause / ause_random,
        "risk_at_10_mm": float(
            uncertainty_cumsum[n_at_ten - 1] / n_at_ten
        ),
    }


def _run_model(
    task: tuple[str, str, np.ndarray, int, int]
) -> tuple[str, dict, dict[str, np.ndarray]]:
    label, npz_path, groups, n_bootstrap, seed = task
    arrays = np.load(npz_path)
    error = arrays["frame_error_mm"]
    uncertainty = arrays["frame_uncertainty"]
    if error.shape != uncertainty.shape:
        raise ValueError(f"Shape mismatch in {npz_path}: {error.shape} vs {uncertainty.shape}")
    if error.shape[0] != groups.size:
        raise ValueError(
            f"Clip-order metadata has {groups.size} rows but {npz_path} has "
            f"{error.shape[0]}"
        )

    unique_groups = np.unique(groups)
    cluster_indices = [np.flatnonzero(groups == group) for group in unique_groups]
    rng = np.random.default_rng(seed)

    point = _metrics(uncertainty, error)
    samples = {key: np.empty(n_bootstrap, dtype=np.float64) for key in point}
    for iteration in range(n_bootstrap):
        selected = rng.integers(0, len(cluster_indices), len(cluster_indices))
        clip_indices = np.concatenate([cluster_indices[index] for index in selected])
        values = _metrics(uncertainty[clip_indices], error[clip_indices])
        for key, value in values.items():
            samples[key][iteration] = value

    summary = {
        "framewise_point_estimate": point,
        "cluster_bootstrap": {
            key: {
                "median": float(np.median(values)),
                "ci_95": [
                    float(np.percentile(values, 2.5)),
                    float(np.percentile(values, 97.5)),
                ],
            }
            for key, values in samples.items()
        },
        "n_bootstrap": n_bootstrap,
        "n_subject_clusters": int(len(unique_groups)),
        "seed": seed,
    }
    return label, summary, samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        action="append",
        nargs=2,
        metavar=("LABEL", "FRAMEWISE_NPZ"),
        required=True,
    )
    parser.add_argument("--data-root", default=ENHANCER_DATA_DIR)
    parser.add_argument(
        "--split-file",
        default=None,
    )
    parser.add_argument("--n-bootstrap", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20260727)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    args.split_file = args.split_file or default_split_file(args.data_root)

    groups = _test_groups(Path(args.data_root), Path(args.split_file))
    tasks = [
        (label, path, groups, args.n_bootstrap, args.seed)
        for label, path in args.model
    ]
    if args.workers > 1:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            results = pool.map(_run_model, tasks)
    else:
        results = [_run_model(task) for task in tasks]

    summaries = {label: summary for label, summary, _ in results}
    sample_sets = {label: samples for label, _, samples in results}
    pairwise = {}
    labels = list(summaries)
    for left_index, left in enumerate(labels):
        for right in labels[left_index + 1 :]:
            comparison = {}
            for metric in sample_sets[left]:
                difference = sample_sets[left][metric] - sample_sets[right][metric]
                comparison[f"{metric}_left_minus_right"] = {
                    "median": float(np.median(difference)),
                    "ci_95": [
                        float(np.percentile(difference, 2.5)),
                        float(np.percentile(difference, 97.5)),
                    ],
                }
            pairwise[f"{left}__vs__{right}"] = comparison

    payload = {
        "resampling_unit": "dataset-subject identifier",
        "models": summaries,
        "paired_cluster_bootstrap_differences": pairwise,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
