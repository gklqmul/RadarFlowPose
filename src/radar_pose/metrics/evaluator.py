"""Consistent metric preparation and naming."""

from __future__ import annotations

from typing import Iterable

import torch

from radar_pose.data.types import DatasetSpec

from .pose import auc_pck, bone_length_mae, mpjpe, pa_mpjpe, pck, spatial_structure_correlation
from .temporal import temporal_errors


def evaluate_pose(
    prediction: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    spec: DatasetSpec,
    pck_thresholds_mm: Iterable[float],
    auc_max_threshold_mm: float,
    auc_step_mm: float,
    make_root_relative: bool = True,
) -> dict[str, float]:
    """Evaluate sequence or single-frame predictions with one metric definition."""
    if prediction.ndim == 3:
        prediction = prediction.unsqueeze(1)
    if target.ndim == 3:
        target = target.unsqueeze(1)
    if valid_mask.ndim == 1:
        valid_mask = valid_mask.unsqueeze(1)
    if make_root_relative:
        prediction = prediction - prediction[:, :, spec.root_joint : spec.root_joint + 1]
        target = target - target[:, :, spec.root_joint : spec.root_joint + 1]
    scale = 1000.0 if spec.coordinate_unit == "meter" else 1.0
    prediction_mm = prediction * scale
    target_mm = target * scale
    valid_prediction = prediction_mm[valid_mask]
    valid_target = target_mm[valid_mask]
    if valid_prediction.numel() == 0:
        raise ValueError("No valid frames were available for evaluation")
    metrics = {
        "mpjpe_mm": float(mpjpe(valid_prediction, valid_target)),
        "pa_mpjpe_mm": float(pa_mpjpe(valid_prediction, valid_target)),
        "bone_length_mae_mm": float(bone_length_mae(valid_prediction, valid_target, spec.edges)),
        "spatial_structure_correlation": float(
            spatial_structure_correlation(valid_prediction, valid_target)
        ),
        "auc_pck": float(auc_pck(valid_prediction, valid_target, auc_max_threshold_mm, auc_step_mm)),
    }
    for threshold in pck_thresholds_mm:
        metrics[f"pck@{int(threshold)}mm"] = float(pck(valid_prediction, valid_target, float(threshold)))
    metrics.update(
        {
            f"{name}_mm": value
            for name, value in temporal_errors(prediction_mm, target_mm, valid_mask).items()
        }
    )
    return metrics
