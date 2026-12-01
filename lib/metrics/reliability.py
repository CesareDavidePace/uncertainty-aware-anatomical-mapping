"""Reliability metrics for uncertainty estimation."""

from __future__ import annotations

import numpy as np
import torch


def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def framewise_position_error(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
    to_mm: bool = True,
) -> torch.Tensor:
    """
    Compute frame-wise position error (mean L2 over landmarks).

    Args:
        pred: (B, T, L, 3) predicted positions.
        target: (B, T, L, 3) target positions.
        mask: (B, T, L) valid landmarks mask.
        to_mm: convert meters to millimeters.
    """
    diff = pred - target
    dist = torch.norm(diff, dim=-1)

    if mask is not None:
        dist = dist * mask
        denom = mask.sum(dim=-1).clamp(min=1.0)
        frame_err = dist.sum(dim=-1) / denom
    else:
        frame_err = dist.mean(dim=-1)

    if to_mm:
        frame_err = frame_err * 1000.0
    return frame_err


def uncertainty_scalar(total_var: torch.Tensor, mode: str = "mean_var") -> torch.Tensor:
    """
    Reduce per-joint variance to a frame-wise uncertainty scalar.

    Args:
        total_var: (B, T, L, 3) total variance.
        mode: "mean_var" or "rmse_var".
    """
    mean_var = total_var.mean(dim=(-1, -2))
    if mode == "rmse_var":
        return torch.sqrt(mean_var)
    if mode == "mean_var":
        return mean_var
    raise ValueError(f"Unknown uncertainty_scalar mode '{mode}'")


def spearman_correlation(uncertainty, error):
    """
    Compute Spearman correlation between uncertainty and error.
    """
    from scipy.stats import spearmanr

    u = _to_numpy(uncertainty).reshape(-1)
    e = _to_numpy(error).reshape(-1)
    if u.size == 0 or e.size == 0:
        return float("nan")
    if np.unique(u).size < 2 or np.unique(e).size < 2:
        return 0.0
    return float(spearmanr(u, e).correlation)


def spearman_degenerate(uncertainty, error) -> bool:
    """
    Return True when Spearman is undefined because one input is constant.
    """
    u = _to_numpy(uncertainty).reshape(-1)
    e = _to_numpy(error).reshape(-1)
    if u.size == 0 or e.size == 0:
        return False
    return bool(np.unique(u).size < 2 or np.unique(e).size < 2)


def risk_coverage_curve(uncertainty, error, num_points: int = 20):
    """
    Compute risk-coverage curve (mean error vs coverage).

    Returns:
        coverages (np.ndarray), risks (np.ndarray)
    """
    u = _to_numpy(uncertainty).reshape(-1)
    e = _to_numpy(error).reshape(-1)

    if u.size == 0:
        return np.array([]), np.array([])

    order = np.argsort(u)
    e_sorted = e[order]
    coverages = np.linspace(0.1, 1.0, num_points)
    risks = []
    for c in coverages:
        k = max(1, int(round(c * len(e_sorted))))
        risks.append(float(np.mean(e_sorted[:k])))
    return coverages, np.array(risks)


def sparsification_curve(uncertainty, error, num_points: int = 100):
    """
    Compute model and oracle sparsification curves.

    alpha is the removed fraction. Curves report normalized remaining
    mean error after removing the alpha fraction of worst samples according
    to uncertainty (model) or true error (oracle).
    """
    u = _to_numpy(uncertainty).reshape(-1)
    e = _to_numpy(error).reshape(-1)

    valid = np.isfinite(u) & np.isfinite(e)
    u = u[valid]
    e = e[valid]
    if u.size == 0:
        return np.array([]), np.array([]), np.array([])

    baseline = float(np.mean(e))
    if baseline <= 0:
        return np.array([]), np.array([]), np.array([])

    alphas = np.linspace(0.0, 0.99, num_points)
    model_order = np.argsort(-u)
    oracle_order = np.argsort(-e)
    model_errors = e[model_order]
    oracle_errors = e[oracle_order]

    model_curve = []
    oracle_curve = []
    n = len(e)
    for alpha in alphas:
        k_remove = min(n - 1, int(round(alpha * n)))
        model_curve.append(float(np.mean(model_errors[k_remove:]) / baseline))
        oracle_curve.append(float(np.mean(oracle_errors[k_remove:]) / baseline))

    return alphas, np.array(model_curve), np.array(oracle_curve)


def ause_score(uncertainty, error, num_points: int = 100):
    """
    Area Under the Sparsification Error curve.

    Lower is better. The score is the area between uncertainty-ranked
    sparsification and oracle sparsification.
    """
    alphas, model_curve, oracle_curve = sparsification_curve(
        uncertainty,
        error,
        num_points=num_points,
    )
    if alphas.size == 0:
        return float("nan")
    sparsification_error = model_curve - oracle_curve
    return float(np.trapz(sparsification_error, alphas))


def ause_random_baseline(error, num_points: int = 100):
    """
    AUSE attained by an uninformative (random) uncertainty ranking.

    A random ranking leaves the normalized remaining mean error at 1.0 in
    expectation, so the area between it and the oracle curve is the largest
    AUSE any ranking can incur for this error distribution. Dividing the
    measured AUSE by this quantity makes AUSE comparable across models with
    different error distributions.
    """
    e = _to_numpy(error).reshape(-1)
    _, _, oracle_curve = sparsification_curve(e, e, num_points=num_points)
    if oracle_curve.size == 0:
        return float("nan")
    alphas = np.linspace(0.0, 0.99, num_points)
    return float(np.trapz(1.0 - oracle_curve, alphas))


def normalized_ause(uncertainty, error, num_points: int = 100):
    """
    AUSE divided by the random-ranking baseline of the same error distribution.

    0.0 denotes oracle ranking, 1.0 an uninformative one.
    """
    denom = ause_random_baseline(error, num_points=num_points)
    if not np.isfinite(denom) or denom <= 0:
        return float("nan")
    return float(ause_score(uncertainty, error, num_points=num_points) / denom)


def outlier_scores(uncertainty, error, threshold_mm: float):
    """
    Compute ROC-AUC and PR-AUC for outlier detection.

    Also reports the outlier prevalence, which is the PR-AUC an uninformative
    ranking would attain. PR-AUC values obtained at different prevalences have
    different baselines, so the two must be read together. ROC-AUC itself is
    prevalence-invariant.
    """
    u = _to_numpy(uncertainty).reshape(-1)
    e = _to_numpy(error).reshape(-1)

    empty = {
        "roc_auc": float("nan"),
        "pr_auc": float("nan"),
        "outlier_prevalence": float("nan"),
        "n_outliers": 0,
        "n_frames": int(e.size),
    }
    if u.size == 0:
        return empty

    y_true = (e > threshold_mm).astype(np.int32)
    n_outliers = int(y_true.sum())
    prevalence = float(n_outliers / y_true.size)

    stats = {
        "outlier_prevalence": prevalence,
        "n_outliers": n_outliers,
        "n_frames": int(y_true.size),
    }

    try:
        from sklearn.metrics import roc_auc_score, average_precision_score
    except Exception:
        return {**empty, **stats}

    if len(np.unique(y_true)) < 2:
        return {**empty, **stats}

    pr_auc = float(average_precision_score(y_true, u))
    return {
        "roc_auc": float(roc_auc_score(y_true, u)),
        "pr_auc": pr_auc,
        "pr_auc_lift": pr_auc / prevalence if prevalence > 0 else float("nan"),
        **stats,
    }
