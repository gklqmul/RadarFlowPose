"""Shared training, validation, testing, and checkpoint workflow."""

from __future__ import annotations

import json
import random
from bisect import bisect_right
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from radar_pose.config import resolve_path
from radar_pose.data import build_dataset_bundle, make_loaders
from radar_pose.metrics import evaluate_pose
from radar_pose.models import build_model
from radar_pose.models.fm import stage1_loss


class WarmupMultiStepLR(torch.optim.lr_scheduler._LRScheduler):
    """The iteration-level scheduler used by the original P4Transformer flow."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        milestones: list[int],
        gamma: float,
        warmup_iters: int,
        warmup_factor: float = 1e-5,
        last_epoch: int = -1,
    ):
        self.milestones = sorted(milestones)
        self.gamma = gamma
        self.warmup_iters = warmup_iters
        self.warmup_factor = warmup_factor
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> list[float]:
        factor = 1.0
        if self.last_epoch < self.warmup_iters:
            alpha = float(self.last_epoch) / max(self.warmup_iters, 1)
            factor = self.warmup_factor * (1.0 - alpha) + alpha
        decay = self.gamma ** bisect_right(self.milestones, self.last_epoch)
        return [base_lr * factor * decay for base_lr in self.base_lrs]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _checkpoint_state(checkpoint: Any) -> dict[str, torch.Tensor]:
    if not isinstance(checkpoint, dict):
        return checkpoint
    for key in ("model_state_dict", "model", "state_dict"):
        if key in checkpoint:
            return checkpoint[key]
    return checkpoint


def _pipeline(config: dict[str, Any], requested: str) -> str:
    if requested == "baseline":
        return config["dataset"]["model_profile"]["baseline"]
    return requested


def _checkpoint_path(
    project_root: Path,
    config: dict[str, Any],
    pipeline: str,
    stage: str | None,
    override: Path | None,
) -> Path:
    if override is not None:
        return resolve_path(project_root, override)
    dataset_name = config["experiment"]["dataset"]
    dataset_checkpoints = config["checkpoints"][dataset_name]
    key = stage if pipeline == "fm" else pipeline
    return resolve_path(project_root, dataset_checkpoints[key])


def _training_config(config: dict[str, Any], pipeline: str, stage: str | None) -> dict[str, Any]:
    if pipeline == "fm":
        assert stage is not None
        return config["training"]["fm"][stage]
    return config["training"][pipeline]


def _model_inputs(
    pipeline: str,
    batch: dict[str, Any],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    radar = batch["radar"].float().to(device)
    pose = batch["pose"].float().to(device)
    valid = batch["valid_mask"].bool().to(device)
    if pipeline == "point_transformer":
        return radar[:, 0], pose[:, 0], valid[:, :1]
    if pipeline == "p4transformer":
        return radar, pose[:, -1], valid[:, -1:]
    return radar, pose, valid


def _predict(
    pipeline: str,
    stage: str | None,
    model: torch.nn.Module,
    radar: torch.Tensor,
    pose: torch.Tensor,
    inference_steps: int,
    solver: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    if pipeline == "fm" and stage == "stage1":
        return model(radar), pose
    if pipeline == "fm":
        return model.inference(radar, steps=inference_steps, method=solver), pose
    if pipeline == "point_transformer":
        return model(radar), pose
    prediction = model(radar).view(radar.shape[0], pose.shape[-2], 3)
    return prediction, pose


def _loss(
    pipeline: str,
    stage: str | None,
    model: torch.nn.Module,
    radar: torch.Tensor,
    pose: torch.Tensor,
    loss_method: str,
) -> torch.Tensor:
    if pipeline == "fm" and stage == "stage1":
        return stage1_loss(model(radar), pose)
    if pipeline == "fm":
        value = getattr(model, loss_method)(radar, pose)
        return value[0] if isinstance(value, tuple) else value
    if pipeline == "point_transformer":
        return model.compute_loss(model(radar), pose)
    prediction = model(radar).view(radar.shape[0], pose.shape[-2], 3)
    return F.mse_loss(prediction, pose)


@torch.no_grad()
def evaluate(
    config: dict[str, Any],
    pipeline: str,
    stage: str | None,
    model: torch.nn.Module,
    loader: Any,
    spec: Any,
    device: torch.device,
) -> tuple[dict[str, float], torch.Tensor, torch.Tensor, torch.Tensor]:
    model.eval()
    predictions: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    steps = int(config["inference"][spec.name]["steps"]) if pipeline == "fm" else 1
    count_padded = bool(config["dataset"].get("count_padded_frames", False))
    for batch in loader:
        radar, pose, valid = _model_inputs(pipeline, batch, device)
        prediction, target = _predict(pipeline, stage, model, radar, pose, steps, spec.fm_solver)
        if count_padded:
            # Original REB3D convention: every frame with non-zero ground truth is valid,
            # including frames padded inside the batch.
            valid = target.abs().sum(dim=(-2, -1)) > 1e-6
            if valid.ndim == 1:
                valid = valid.unsqueeze(1)
        predictions.append(prediction.detach().cpu())
        targets.append(target.detach().cpu())
        masks.append(valid.detach().cpu())
    if not predictions:
        raise RuntimeError("The selected evaluation split is empty")
    if len({item.shape[1] for item in predictions if item.ndim == 4}) > 1:
        # Batches may have different sequence lengths; pad with masked-out zeros.
        length = max(item.shape[1] for item in predictions)
        def pad(item: torch.Tensor) -> torch.Tensor:
            shape = list(item.shape)
            shape[1] = length - item.shape[1]
            return torch.cat([item, item.new_zeros(shape)], dim=1)
        predictions = [pad(item) for item in predictions]
        targets = [pad(item) for item in targets]
        masks = [pad(item) for item in masks]
    prediction = torch.cat(predictions)
    target = torch.cat(targets)
    valid_mask = torch.cat(masks)
    evaluation = config["evaluation"]
    metrics = evaluate_pose(
        prediction,
        target,
        valid_mask,
        spec,
        pck_thresholds_mm=evaluation["pck_thresholds_mm"],
        auc_max_threshold_mm=float(evaluation["auc_max_threshold_mm"]),
        auc_step_mm=float(evaluation["auc_step_mm"]),
        make_root_relative=bool(evaluation["root_relative"]),
    )
    return metrics, prediction, target, valid_mask


def _load_stage1_for_stage2(
    project_root: Path,
    config: dict[str, Any],
    model: torch.nn.Module,
    dataset_name: str,
) -> None:
    path = resolve_path(project_root, config["checkpoints"][dataset_name]["stage1"])
    model.load_pretrained_stage1(path, freeze=True)


def run_experiment(
    project_root: Path,
    config: dict[str, Any],
    requested_pipeline: str,
    mode: str,
    stage: str | None,
    checkpoint_override: Path | None,
    run_dir: Path,
) -> dict[str, float]:
    """Run one train or test job and write its metrics to the run directory."""
    pipeline = _pipeline(config, requested_pipeline)
    if pipeline == "fm" and stage not in {"stage1", "stage2"}:
        raise ValueError("FM requires --stage stage1 or --stage stage2")
    if pipeline != "fm" and stage is not None:
        raise ValueError("--stage is used only by the FM pipeline")
    dataset_name = config["experiment"]["dataset"]
    expected_baseline = config["dataset"]["model_profile"]["baseline"]
    if pipeline in {"point_transformer", "p4transformer"} and pipeline != expected_baseline:
        raise ValueError(f"{dataset_name} uses {expected_baseline}, not {pipeline}")

    device_name = config["project"]["device"]
    device = torch.device(device_name if torch.cuda.is_available() else "cpu")
    set_seed(int(config["project"]["seed"]))
    bundle = build_dataset_bundle(config["dataset"], pipeline, stage)
    train_config = _training_config(config, pipeline, stage)
    loaders = make_loaders(
        bundle,
        batch_size=int(train_config["batch_size"]),
        num_workers=int(config["dataset"].get("num_workers", 0)),
    )
    model = build_model(project_root, pipeline, stage, bundle.spec, config).to(device)
    checkpoint_path = _checkpoint_path(project_root, config, pipeline, stage, checkpoint_override)

    if mode == "test":
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(_checkpoint_state(checkpoint), strict=False)
        evaluation_loader = loaders["test"]
    elif mode == "train":
        if pipeline == "fm" and stage == "stage2":
            _load_stage1_for_stage2(project_root, config, model, dataset_name)
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer_class = torch.optim.Adam if pipeline == "p4transformer" else torch.optim.AdamW
        optimizer = optimizer_class(
            parameters,
            lr=float(train_config["learning_rate"]),
            weight_decay=float(train_config["weight_decay"]),
        )
        if pipeline == "p4transformer":
            iterations = max(len(loaders["train"]), 1)
            scheduler: Any = WarmupMultiStepLR(
                optimizer,
                milestones=[int(value) * iterations for value in train_config["lr_milestones"]],
                gamma=float(train_config["lr_gamma"]),
                warmup_iters=int(train_config["lr_warmup_epochs"]) * iterations,
            )
        else:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                patience=int(train_config["scheduler_patience"]),
                factor=float(train_config["scheduler_factor"]),
            )
        amp_enabled = device.type == "cuda"
        amp_dtype = torch.bfloat16 if train_config["amp_dtype"] == "bfloat16" else torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
        best_mpjpe = float("inf")
        best_path = run_dir / "best.pt"
        for epoch in range(1, int(train_config["epochs"]) + 1):
            model.train()
            losses: list[float] = []
            for batch in loaders["train"]:
                radar, pose, _ = _model_inputs(pipeline, batch, device)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    loss = _loss(pipeline, stage, model, radar, pose, bundle.spec.fm_loss_method)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(parameters, float(train_config["gradient_clip"]))
                scaler.step(optimizer)
                scaler.update()
                if pipeline == "p4transformer":
                    scheduler.step()
                losses.append(float(loss.detach()))
            if epoch % int(train_config["validate_every"]) == 0:
                metrics, _, _, _ = evaluate(
                    config, pipeline, stage, model, loaders["validation"], bundle.spec, device
                )
                if pipeline != "p4transformer":
                    scheduler.step(metrics["mpjpe_mm"])
                mean_loss = float(np.mean(losses)) if losses else float("nan")
                print(f"epoch={epoch} loss={mean_loss:.6f} mpjpe_mm={metrics['mpjpe_mm']:.3f}")
                if metrics["mpjpe_mm"] < best_mpjpe:
                    best_mpjpe = metrics["mpjpe_mm"]
                    payload = {
                        "epoch": epoch,
                        "pipeline": pipeline,
                        "dataset": dataset_name,
                        "stage": stage,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "metrics": metrics,
                    }
                    torch.save(payload, best_path)
                    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(payload, checkpoint_path)
        if best_path.is_file():
            model.load_state_dict(_checkpoint_state(torch.load(best_path, map_location=device)), strict=False)
        evaluation_loader = loaders["validation"]
    else:
        raise ValueError(f"Unknown mode: {mode}")

    metrics, prediction, target, valid_mask = evaluate(
        config, pipeline, stage, model, evaluation_loader, bundle.spec, device
    )
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    if config["evaluation"].get("save_predictions", False):
        np.savez_compressed(
            run_dir / "predictions.npz",
            prediction=prediction.numpy(),
            target=target.numpy(),
            valid_mask=valid_mask.numpy(),
        )
    return metrics
