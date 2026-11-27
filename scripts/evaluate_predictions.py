#!/usr/bin/env python3
"""Evaluate a model-independent prediction archive with one metric definition."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from radar_pose.config import load_experiment  # noqa: E402
from radar_pose.data import dataset_spec  # noqa: E402
from radar_pose.metrics import evaluate_pose  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path, help=".npz containing prediction and target arrays")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/main.yaml")
    parser.add_argument("--dataset", required=True, choices=("reb3d", "mmfi", "mmbody"))
    parser.add_argument("--prediction-key", default="prediction")
    parser.add_argument("--target-key", default="target")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_experiment(PROJECT_ROOT, args.config, args.dataset)
    spec = dataset_spec(config["dataset"])
    evaluation = config["evaluation"]
    with np.load(args.archive) as archive:
        prediction = torch.from_numpy(archive[args.prediction_key]).float()
        target = torch.from_numpy(archive[args.target_key]).float()
        if "valid_mask" in archive:
            valid_mask = torch.from_numpy(archive["valid_mask"]).bool()
        else:
            shape = prediction.shape[:2] if prediction.ndim == 4 else (prediction.shape[0], 1)
            valid_mask = torch.ones(shape, dtype=torch.bool)
        metrics = evaluate_pose(
            prediction,
            target,
            valid_mask,
            spec,
            pck_thresholds_mm=evaluation["pck_thresholds_mm"],
            auc_max_threshold_mm=evaluation["auc_max_threshold_mm"],
            auc_step_mm=evaluation["auc_step_mm"],
            make_root_relative=evaluation["root_relative"],
        )
    payload = json.dumps(metrics, indent=2, ensure_ascii=False)
    print(payload)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

