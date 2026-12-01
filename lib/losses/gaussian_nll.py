"""Gaussian negative log-likelihood loss for heteroscedastic regression."""

from __future__ import annotations

import torch


def gaussian_nll_loss(
    mu: torch.Tensor,
    log_var: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
    clamp_min: float = -10.0,
    clamp_max: float = 10.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Numerically stable Gaussian NLL for diagonal covariance.

    Args:
        mu: (B, T, L, 3) predicted mean.
        log_var: (B, T, L, 3) or broadcastable predicted log-variance.
        target: (B, T, L, 3) target positions.
        mask: (B, T, L) valid landmark mask.
        clamp_min: minimum log-variance.
        clamp_max: maximum log-variance.
        eps: small constant for stability.

    Returns:
        Scalar loss averaged over valid elements.
    """
    if mu.shape != target.shape:
        raise ValueError(f"mu shape {mu.shape} does not match target shape {target.shape}")

    eps = float(eps)
    log_var = log_var.clamp(min=clamp_min, max=clamp_max)
    var = torch.exp(log_var) + eps

    nll = 0.5 * ((target - mu) ** 2 / var + log_var)

    if mask is None:
        return nll.mean()

    if mask.dim() != 3:
        raise ValueError(f"mask should have shape (B, T, L), got {mask.shape}")

    mask = mask.unsqueeze(-1).to(dtype=mu.dtype)
    nll = nll * mask

    denom = mask.sum() * mu.size(-1)
    return nll.sum() / (denom + eps)
