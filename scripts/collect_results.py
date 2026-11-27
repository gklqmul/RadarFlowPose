#!/usr/bin/env python3
"""Collect every metrics.json below a runs directory into one CSV file."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, nargs="?", default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("runs/summary.csv"))
    args = parser.parse_args()
    rows = []
    for path in sorted(args.runs.rglob("metrics.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        row["run"] = str(path.parent)
        rows.append(row)
    if not rows:
        raise SystemExit(f"No metrics.json files found below {args.runs}")
    columns = ["run"] + sorted({key for row in rows for key in row if key != "run"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(args.output)


if __name__ == "__main__":
    main()

