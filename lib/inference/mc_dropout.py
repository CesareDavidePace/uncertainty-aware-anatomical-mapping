"""MC Dropout inference utilities."""

from __future__ import annotations

import torch
import torch.nn as nn


def enable_mc_dropout(model: nn.Module) -> None:
    """
    Enable dropout layers during evaluation while keeping BatchNorm in eval mode.

    Args:
        model: Model or LightningModule.
    """
    for module in model.modules():
        if isinstance(
            module,
            (nn.Dropout, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout),
        ):
            module.train()
        elif isinstance(
            module,
            (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d),
        ):
            module.eval()
        elif isinstance(module, (nn.RNNBase, nn.RNN, nn.GRU, nn.LSTM)):
            # LSTM/GRU/RNN dropout is gated by module.training, not nn.Dropout
            module.train()


def mc_dropout_predict(
    model: nn.Module,
    inputs,
    mc_samples: int = 50,
    clamp_min: float = -10.0,
    clamp_max: float = 10.0,
    eps: float = 1e-6,
):
    """
    Run MC Dropout sampling and compute epistemic/aleatoric uncertainties.

    Returns:
        mu_final: mean of predicted means, shape (B, T, L, 3)
        epistemic_var: variance across predicted means
        aleatoric_var: mean predicted variance
        total_var: epistemic_var + aleatoric_var
    """
    model.eval()
    enable_mc_dropout(model)

    if not isinstance(inputs, (tuple, list)):
        inputs = (inputs,)

    mus = []
    log_vars = []

    with torch.no_grad():
        for _ in range(mc_samples):
            out = model(*inputs)
            if isinstance(out, (tuple, list)) and len(out) == 2:
                mu, log_var = out
                mus.append(mu)
                log_vars.append(log_var)
            else:
                mus.append(out)

    mu_stack = torch.stack(mus, dim=0)
    mu_final = mu_stack.mean(dim=0)
    epistemic_var = mu_stack.var(dim=0, unbiased=False)

    if log_vars:
        log_var_stack = torch.stack(log_vars, dim=0).clamp(min=clamp_min, max=clamp_max)
        aleatoric_var = torch.exp(log_var_stack) + eps
        aleatoric_var = aleatoric_var.mean(dim=0)
        if aleatoric_var.shape[-1] == 1:
            aleatoric_var = aleatoric_var.expand_as(mu_final)
    else:
        aleatoric_var = torch.zeros_like(mu_final)

    total_var = epistemic_var + aleatoric_var
    return mu_final, epistemic_var, aleatoric_var, total_var
