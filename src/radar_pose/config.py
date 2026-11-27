"""Configuration loading and command-line override helpers."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def deep_merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    """Return a recursive merge without modifying either input mapping."""
    result = deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def load_experiment(
    project_root: Path,
    main_path: Path,
    dataset: str,
    data_root: str | Path | None = None,
) -> dict[str, Any]:
    """Load the main configuration and the selected dataset profile.

    The dataset ``root`` is resolved relative to the project root unless it is absolute.
    ``data_root`` replaces the root from the dataset profile when given.
    """
    main = load_yaml(main_path)
    profile_path = Path(main["dataset_configs"][dataset])
    if not profile_path.is_absolute():
        profile_path = project_root / profile_path
    profile = load_yaml(profile_path)
    if data_root is not None:
        profile["root"] = str(data_root)
    profile["root"] = str(resolve_path(project_root, profile["root"]))
    overrides = profile.pop("experiment_overrides", {})
    merged = deep_merge(main, overrides)
    merged["dataset"] = profile
    merged["experiment"]["dataset"] = dataset
    merged["resolved_dataset_config"] = str(profile_path)
    return merged


def resolve_path(project_root: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else project_root / path
