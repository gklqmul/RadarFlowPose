"""Sequence-level velocity, acceleration, and jerk metrics."""

from __future__ import annotations

import torch


def _difference(sequence: torch.Tensor, order: int) -> torch.Tensor:
    result = sequence
    for _ in range(order):
        result = result[:, 1:] - result[:, :-1]
    return result


def _difference_mask(valid_mask: torch.Tensor, order: int) -> torch.Tensor:
    result = valid_mask
    for _ in range(order):
        result = result[:, 1:] & result[:, :-1]
    return result


def _masked_joint_error(error: torch.Tensor, mask: torch.Tensor) -> float | None:
    frame_error = torch.norm(error, dim=-1).mean(dim=-1)
    values = frame_error[mask]
    return float(values.mean()) if values.numel() else None


def temporal_errors(
    prediction: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
) -> dict[str, float]:
    """Return errors in coordinate units per frame, frame squared, and frame cubed."""
    result: dict[str, float] = {}
    names = {1: "mpjve", 2: "mpjae", 3: "mpjje"}
    for order, name in names.items():
        if prediction.shape[1] <= order:
            continue
        error = _difference(prediction, order) - _difference(target, order)
        value = _masked_joint_error(error, _difference_mask(valid_mask, order))
        if value is not None:
            result[name] = value
    return result
