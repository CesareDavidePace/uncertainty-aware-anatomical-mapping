"""Inference utilities."""

from .mc_dropout import enable_mc_dropout, mc_dropout_predict

__all__ = ["enable_mc_dropout", "mc_dropout_predict"]
