#!/usr/bin/env python3
"""Train or test one configured model and dataset."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from radar_pose.config import load_experiment, resolve_path  # noqa: E402
from radar_pose.engine import run_experiment  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/main.yaml")
    parser.add_argument("--dataset", choices=("reb3d", "mmfi", "mmbody"))
    parser.add_argument(
        "--pipeline",
        choices=("fm", "baseline", "point_transformer", "p4transformer"),
    )
    parser.add_argument("--mode", choices=("train", "test"))
    parser.add_argument("--stage", choices=("stage1", "stage2"))
    parser.add_argument(
        "--data-root",
        type=Path,
        help="Dataset directory; overrides 'root' in the dataset profile.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Checkpoint to load (test) or save to (train); overrides configs/main.yaml.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as handle:
        defaults = yaml.safe_load(handle)
    dataset = args.dataset or defaults["experiment"]["dataset"]
    data_root = args.data_root.expanduser().resolve() if args.data_root else None
    config = load_experiment(PROJECT_ROOT, args.config, dataset, data_root)
    pipeline = args.pipeline or config["experiment"]["pipeline"]
    mode = args.mode or config["experiment"]["mode"]
    resolved_pipeline = config["dataset"]["model_profile"]["baseline"] if pipeline == "baseline" else pipeline
    stage = (args.stage or config["experiment"].get("stage")) if resolved_pipeline == "fm" else None
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    stage_folder = stage if stage is not None else "model"
    output_root = resolve_path(PROJECT_ROOT, config["project"]["output_dir"])
    run_dir = output_root / resolved_pipeline / dataset / stage_folder / timestamp
    plan = {
        "dataset": dataset,
        "requested_pipeline": pipeline,
        "resolved_pipeline": resolved_pipeline,
        "mode": mode,
        "stage": stage,
        "dataset_config": config["resolved_dataset_config"],
        "run_dir": str(run_dir),
    }
    print(yaml.safe_dump(plan, sort_keys=False))
    if args.dry_run:
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    metrics = run_experiment(
        PROJECT_ROOT,
        config,
        requested_pipeline=pipeline,
        mode=mode,
        stage=stage,
        checkpoint_override=args.checkpoint,
        run_dir=run_dir,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
