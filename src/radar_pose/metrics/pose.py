"""Frame-level pose metrics."""

from __future__ import annotations

import torch


def mpjpe(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.norm(prediction - target, dim=-1).mean()


def procrustes_align(prediction: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    pred_mean = prediction.mean(dim=1, keepdim=True)
    target_mean = target.mean(dim=1, keepdim=True)
    pred_centered = prediction - pred_mean
    target_centered = target - target_mean
    covariance = pred_centered.transpose(1, 2) @ target_centered
    left, singular, right_t = torch.linalg.svd(covariance)
    right = right_t.transpose(1, 2)
    determinant = torch.det(right @ left.transpose(1, 2))
    sign = torch.ones_like(determinant)
    sign[determinant < 0] = -1
    correction = torch.eye(3, device=prediction.device, dtype=prediction.dtype)
    correction = correction.unsqueeze(0).repeat(prediction.shape[0], 1, 1)
    correction[:, 2, 2] = sign
    rotation = right @ correction @ left.transpose(1, 2)
    variance = (pred_centered**2).sum(dim=(1, 2)) + eps
    scale = (singular[:, 0] + singular[:, 1] + sign * singular[:, 2]) / variance
    return scale.view(-1, 1, 1) * (pred_centered @ rotation.transpose(1, 2)) + target_mean


def pa_mpjpe(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return mpjpe(procrustes_align(prediction, target), target)


def pck(prediction: torch.Tensor, target: torch.Tensor, threshold: float) -> torch.Tensor:
    error = torch.norm(prediction - target, dim=-1)
    return (error < threshold).float().mean()


def auc_pck(prediction: torch.Tensor, target: torch.Tensor, max_threshold: float, step: float) -> torch.Tensor:
    thresholds = torch.arange(
        0.0,
        max_threshold + 1e-6,
        step,
        device=prediction.device,
        dtype=prediction.dtype,
    )
    error = torch.norm(prediction - target, dim=-1)
    values = torch.stack([(error < threshold).float().mean() for threshold in thresholds])
    return torch.trapz(values, thresholds) / max_threshold


def bone_length_mae(
    prediction: torch.Tensor,
    target: torch.Tensor,
    edges: tuple[tuple[int, int], ...],
) -> torch.Tensor:
    first = torch.tensor([edge[0] for edge in edges], device=prediction.device)
    second = torch.tensor([edge[1] for edge in edges], device=prediction.device)
    pred_length = torch.norm(prediction[:, first] - prediction[:, second], dim=-1)
    target_length = torch.norm(target[:, first] - target[:, second], dim=-1)
    return (pred_length - target_length).abs().mean()


def spatial_structure_correlation(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    joint_count = prediction.shape[1]
    pred_distance = torch.cdist(prediction, prediction)
    target_distance = torch.cdist(target, target)
    keep = ~torch.eye(joint_count, dtype=torch.bool, device=prediction.device)
    pred_distance = pred_distance[:, keep]
    target_distance = target_distance[:, keep]
    pred_centered = pred_distance - pred_distance.mean(dim=1, keepdim=True)
    target_centered = target_distance - target_distance.mean(dim=1, keepdim=True)
    numerator = (pred_centered * target_centered).sum(dim=1)
    denominator = torch.sqrt(
        (pred_centered**2).sum(dim=1) * (target_centered**2).sum(dim=1)
    ) + 1e-8
    return (numerator / denominator).mean()
