#!/usr/bin/env python3
"""
Build a smaller baseline subset from the corrected AIHub raw-pair dataset.

The source dataset is already location-safe across train/val/test. This script
samples within each existing split, so split leakage remains zero.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_ROOT = REPO_ROOT / "datasets_cd" / "AIHub_urban_building_change_processed_rawpair_locationsafe_v1"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "datasets_cd" / "AIHub_urban_building_change_processed_baseline5k_v1"

SPLITS = ("train", "val", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a smaller raw-pair baseline subset dataset.")
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--target-total", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_manifest(source_root: Path) -> tuple[list[dict[str, str]], list[str]]:
    manifest_path = source_root / "manifest.csv"
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = reader.fieldnames or []
    if not rows:
        raise ValueError(f"No rows found in manifest: {manifest_path}")
    return rows, fieldnames


def side_type(row: dict[str, str]) -> str:
    left = int(row.get("left_polygon_count", 0))
    right = int(row.get("right_polygon_count", 0))
    boundary = int(row.get("boundary_polygon_count", 0))
    if boundary > 0 or (left > 0 and right > 0):
        return "mixed"
    if left > 0:
        return "left_only"
    if right > 0:
        return "right_only"
    return "unknown"


def allocate_counts(total_target: int, counts_by_key: dict[object, int]) -> dict[object, int]:
    total_available = sum(counts_by_key.values())
    if total_target > total_available:
        raise ValueError(f"Requested {total_target} but only {total_available} available")
    if total_target == total_available:
        return dict(counts_by_key)

    raw_alloc: dict[object, float] = {
        key: total_target * (count / total_available) for key, count in counts_by_key.items()
    }
    alloc: dict[object, int] = {key: min(counts_by_key[key], math.floor(value)) for key, value in raw_alloc.items()}
    assigned = sum(alloc.values())
    remainder = total_target - assigned

    ranked = sorted(
        counts_by_key.keys(),
        key=lambda key: (raw_alloc[key] - alloc[key], counts_by_key[key], str(key)),
        reverse=True,
    )
    for key in ranked:
        if remainder <= 0:
            break
        if alloc[key] < counts_by_key[key]:
            alloc[key] += 1
            remainder -= 1

    if sum(alloc.values()) != total_target:
        raise RuntimeError(f"Allocation failed: expected {total_target}, got {sum(alloc.values())}")
    return alloc


def make_relative_symlink(target: Path, link_path: Path) -> None:
    if link_path.exists() or link_path.is_symlink():
        link_path.unlink()
    link_path.parent.mkdir(parents=True, exist_ok=True)
    link_path.symlink_to(target)


def write_split_files(output_root: Path, rows_by_split: dict[str, list[dict[str, str]]]) -> None:
    splits_dir = output_root / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    for split_name in SPLITS:
        sample_ids = sorted(row["pair_id"] for row in rows_by_split[split_name])
        (splits_dir / f"{split_name}.txt").write_text("\n".join(sample_ids) + "\n", encoding="utf-8")


def write_manifest(output_root: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    with (output_root / "manifest.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_summary(output_root: Path, source_root: Path, rows: list[dict[str, str]]) -> None:
    summary: dict[str, object] = {
        "source_root": str(source_root.resolve()),
        "samples": len(rows),
        "unique_locations": len({row["location_key"] for row in rows}),
        "split_counts": Counter(row["split"] for row in rows),
        "zone_counts": Counter(row["zone_code"] for row in rows),
        "year_a_counts": Counter(row["year_a"] for row in rows),
        "side_type_counts": Counter(side_type(row) for row in rows),
    }

    changed_pixels = sum(int(row["changed_pixels"]) for row in rows)
    total_pixels = sum(int(row["total_pixels"]) for row in rows)
    summary["changed_pixels"] = changed_pixels
    summary["total_pixels"] = total_pixels
    summary["changed_ratio"] = changed_pixels / total_pixels if total_pixels else 0.0

    by_split: dict[str, dict[str, object]] = {}
    for split_name in SPLITS:
        split_rows = [row for row in rows if row["split"] == split_name]
        split_changed = sum(int(row["changed_pixels"]) for row in split_rows)
        split_total = sum(int(row["total_pixels"]) for row in split_rows)
        by_split[split_name] = {
            "samples": len(split_rows),
            "unique_locations": len({row["location_key"] for row in split_rows}),
            "changed_pixels": split_changed,
            "total_pixels": split_total,
            "changed_ratio": split_changed / split_total if split_total else 0.0,
            "zone_counts": dict(sorted(Counter(row["zone_code"] for row in split_rows).items())),
            "year_a_counts": dict(sorted(Counter(row["year_a"] for row in split_rows).items())),
            "side_type_counts": dict(sorted(Counter(side_type(row) for row in split_rows).items())),
        }
    summary["by_split"] = by_split

    with (output_root / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


def main() -> None:
    args = parse_args()
    source_root = args.source_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()

    rows, fieldnames = load_manifest(source_root)
    split_to_rows: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        split_to_rows[row["split"]].append(row)

    split_targets = allocate_counts(
        args.target_total,
        {split_name: len(split_to_rows[split_name]) for split_name in SPLITS},
    )

    rng = random.Random(args.seed)
    selected_rows: list[dict[str, str]] = []
    for split_name in SPLITS:
        split_rows = split_to_rows[split_name]
        strata: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
        for row in split_rows:
            key = (row["zone_code"], row["year_a"], side_type(row))
            strata[key].append(row)

        stratum_targets = allocate_counts(
            split_targets[split_name],
            {key: len(items) for key, items in strata.items()},
        )

        for key, items in strata.items():
            items = list(items)
            rng.shuffle(items)
            selected_rows.extend(items[: stratum_targets[key]])

    if len(selected_rows) != args.target_total:
        raise RuntimeError(f"Expected {args.target_total} rows, got {len(selected_rows)}")

    selected_rows.sort(key=lambda row: (row["split"], row["pair_id"]))
    rows_by_split = {split_name: [row for row in selected_rows if row["split"] == split_name] for split_name in SPLITS}

    output_root.mkdir(parents=True, exist_ok=True)
    make_relative_symlink(source_root / "pair", output_root / "pair")
    make_relative_symlink(source_root / "label", output_root / "label")
    write_split_files(output_root, rows_by_split)
    write_manifest(output_root, selected_rows, fieldnames)
    write_summary(output_root, source_root, selected_rows)

    print(f"Source root: {source_root}")
    print(f"Output root: {output_root}")
    print(f"Target total: {args.target_total}")
    for split_name in SPLITS:
        split_rows = rows_by_split[split_name]
        changed_pixels = sum(int(row["changed_pixels"]) for row in split_rows)
        total_pixels = sum(int(row["total_pixels"]) for row in split_rows)
        ratio = changed_pixels / total_pixels if total_pixels else 0.0
        print(
            f"{split_name}: samples={len(split_rows)} | "
            f"unique_locations={len({row['location_key'] for row in split_rows})} | "
            f"changed_ratio={ratio:.4%}"
        )


if __name__ == "__main__":
    main()
