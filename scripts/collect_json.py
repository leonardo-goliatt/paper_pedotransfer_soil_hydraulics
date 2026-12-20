#!/usr/bin/env python3
"""Collect every JSON file into a single json/ folder.

Relative paths are preserved under json/, so files with the same
name from different experiments never collide and origin stays
traceable. A manifest.csv maps each collected file to its origin.

Usage, from the repository root:
    python3 scripts/collect_json.py --dry-run   # list only
    python3 scripts/collect_json.py             # move files
    python3 scripts/collect_json.py --copy      # copy, keep originals
"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "json"
SKIP = {".git", "json", "__pycache__", ".venv"}


def find_json() -> list[Path]:
    found = []
    for path in ROOT.rglob("*.json"):
        if SKIP.intersection(path.relative_to(ROOT).parts):
            continue
        found.append(path)
    return sorted(found)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--copy", action="store_true")
    args = parser.parse_args()
    files = find_json()
    print(f"{len(files)} JSON files found")
    rows = []
    for source in files:
        relative = source.relative_to(ROOT)
        target = DEST / relative
        rows.append({"origin": str(relative),
                     "collected": str(target.relative_to(ROOT)),
                     "bytes": source.stat().st_size})
        if args.dry_run:
            print(relative, "->", target.relative_to(ROOT))
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if args.copy:
            shutil.copy2(source, target)
        else:
            shutil.move(str(source), str(target))
    if not args.dry_run and rows:
        DEST.mkdir(parents=True, exist_ok=True)
        with (DEST / "manifest.csv").open(
                "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=["origin", "collected", "bytes"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"Manifest: {DEST / 'manifest.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
