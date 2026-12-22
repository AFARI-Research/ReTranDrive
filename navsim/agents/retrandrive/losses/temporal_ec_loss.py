"""Differentiable overlapping-trajectory transition loss for Stage 2 IL."""

from __future__ import annotations

from typing import Optional

import torch


def temporal_ec_position_loss(
    current: torch.Tensor,
    previous: torch.Tensor,
    valid: Optional[torch.Tensor] = None,
    dt: float = 0.5,
) -> torch.Tensor:
    """Penalize position disagreement on the temporally overlapping plan.

    ``previous`` is expressed in the current ego frame by the cache builder.
    With 0.5 s trajectory sampling and adjacent observations, one plan point
    has elapsed, hence ``current[:-1]`` is aligned with ``previous[1:]``.
    Distance is mapped with ``d / (d + 1 m)`` to keep the auxiliary loss in
    [0, 1) without creating a zero-gradient region for large initial errors.
    Production EC remains simulator-based.
    """
    if current.ndim != 3 or previous.ndim != 3 or current.shape != previous.shape:
        raise ValueError(f"Expected equal [batch,time,3] tensors, got {current.shape}, {previous.shape}")
    del dt  # Kept in the signature for configuration/checkpoint compatibility.
    delta = current[:, :-1, :2] - previous[:, 1:, :2]
    distance = torch.linalg.vector_norm(delta, dim=-1)
    loss = (distance / (distance + 1.0)).mean(dim=-1)
    if valid is not None:
        valid = valid.to(loss.dtype).reshape_as(loss)
        return (loss * valid).sum() / valid.sum().clamp_min(1.0)
    return loss.mean()


# Compatibility for external code importing the old helper name.
temporal_ec_hinge_loss = temporal_ec_position_loss
