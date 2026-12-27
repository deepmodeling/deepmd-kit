# SPDX-License-Identifier: LGPL-3.0-or-later
"""Slice-wise momentum alignment and damping for Muon."""

import math

import torch

# Magma-lite constants (Muon path update damping only)
MAGMA_TAU: float = 2.0
MAGMA_EMA_DECAY: float = 0.9
MAGMA_MIN_SCALE: float = 0.1
MAGMA_EPS: float = 1e-12
MAGMA_SIGMOID_MIN: float = 1.0 / (1.0 + math.exp(1.0 / MAGMA_TAU))
MAGMA_SIGMOID_MAX: float = 1.0 / (1.0 + math.exp(-1.0 / MAGMA_TAU))


def damping(
    momentum: torch.Tensor, grad: torch.Tensor, score: torch.Tensor
) -> torch.Tensor:
    """Advance the alignment EMA independently for each matrix slice."""
    m = momentum.reshape(score.numel(), -1).float()
    g = grad.reshape_as(m).float()
    dot = (m * g).sum(dim=1)
    denom = (m.norm(dim=1) * g.norm(dim=1)).clamp_min(MAGMA_EPS)
    cosine = (dot / denom).clamp(-1.0, 1.0)
    raw = (torch.sigmoid(cosine / MAGMA_TAU) - MAGMA_SIGMOID_MIN) / (
        MAGMA_SIGMOID_MAX - MAGMA_SIGMOID_MIN
    )
    score.mul_(MAGMA_EMA_DECAY).add_(raw.clamp(0.0, 1.0), alpha=1.0 - MAGMA_EMA_DECAY)
    return MAGMA_MIN_SCALE + (1.0 - MAGMA_MIN_SCALE) * score
