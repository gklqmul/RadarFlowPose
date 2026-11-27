"""Construct the FM, PointTransformer, and P4Transformer models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from radar_pose.data.types import DatasetSpec

from .fm import RadarPoseRefiner, RadarStage1Model
from .p4transformer import load_p4transformer
from .point_transformer import HPEBaseline


def build_model(
    project_root: Path,
    pipeline: str,
    stage: str | None,
    spec: DatasetSpec,
    config: dict[str, Any],
):
    if pipeline == "fm":
        parameters = config["models"]["fm"]
        common = {
            "spec": spec,
            "in_channels": int(parameters["in_channels"]),
            "radar_embed_dim": int(parameters["radar_embed_dim"]),
            "num_latents": int(parameters["num_latents"]),
        }
        if stage == "stage1":
            return RadarStage1Model(**common, use_direct_head=bool(parameters.get("use_direct_head", False)))
        if stage == "stage2":
            return RadarPoseRefiner(
                **common,
                refine_embed_dim=int(parameters["refine_embed_dim"]),
                local_radius=float(parameters["local_radius"]),
            )
        raise ValueError("FM supports only stage1 and stage2")

    if pipeline == "point_transformer":
        if spec.name not in {"reb3d", "mmfi"}:
            raise ValueError("PointTransformer is configured only for REB3D and MM-Fi")
        parameters = config["models"]["point_transformer"]
        return HPEBaseline(
            num_joints=spec.num_joints,
            input_dim=int(parameters["input_dim"]),
            depth=int(parameters["depth"]),
        )

    if pipeline == "p4transformer":
        if spec.name != "mmbody":
            raise ValueError("P4Transformer is configured only for mmBody")
        parameters = dict(config["models"]["p4transformer"])
        parameters["features"] = int(parameters.get("features", 3))
        return load_p4transformer(project_root)(**parameters)

    raise KeyError(f"Unknown pipeline: {pipeline}")
