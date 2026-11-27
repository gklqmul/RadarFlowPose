"""Loader for the vendored P4Transformer definition."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any


def load_p4transformer(project_root: Path) -> Any:
    source_dir = project_root / "vendor" / "p4transformer"
    for path in (source_dir / "modules", source_dir):
        value = str(path)
        if value not in sys.path:
            sys.path.insert(0, value)
    spec = importlib.util.spec_from_file_location("selected_p4transformer", source_dir / "model.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load P4Transformer from {source_dir}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.P4Transformer
