#!/usr/bin/env python3
"""
Build a corrected processed AIHub dataset from the raw paired TIFF files.

Each raw TIFF is already a before/after pair in (N year, N+1 year) form.
This script:
1. symlinks the raw pair TIFF into a processed dataset
2. rasterizes a single 754x754 binary change mask from the pair-coordinate JSON
3. builds a location-safe train/val/test split across the full dataset
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_ROOT = (
    REPO_ROOT
    / "datasets_cd"
    / "AIHub_urban_building_change"
    / "139.항공영상_도시건물_변화탐지_데이터"
    / "01.데이터"
)
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "datasets_cd" / "AIHub_urban_building_change_processed_rawpair_locationsafe_v1"

SPLIT_NAMES = ("train", "val", "test")
OFFICIAL_SPLIT_NAMES = ("1.Training", "2.Validation")
MANIFEST_FIELDS = [
    "pair_id",
    "split",
    "official_split",
    "year_a",
    "year_b",
    "year_gap",
    "location_key",
    "zone_dir",
    "zone_code",
    "zone_name",
    "info_category",
    "pair_path",
    "mask_path",
    "pair_width",
    "pair_height",
    "tile_width",
    "tile_height",
    "annotation_count",
    "left_polygon_count",
    "right_polygon_count",
    "boundary_polygon_count",
    "shape_full_count",
    "shape_cut_count",
    "shift_new_count",
    "shift_removed_count",
    "shift_updated_count",
    "update_counts_json",
    "changed_pixels",
    "total_pixels",
    "changed_ratio",
    "raw_pair_rel",
    "raw_label_rel",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare corrected AIHub raw-pair dataset.")
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0, help="Optional sample limit for debugging.")
    return parser.parse_args()


def sample_id_from_label_name(label_name: str) -> str:
    if not label_name.endswith(".tif.json"):
        raise ValueError(f"Unexpected label filename: {label_name}")
    return label_name[: -len(".tif.json")]


def official_split_from_path(path: Path) -> str:
    for part in path.parts:
        if part in OFFICIAL_SPLIT_NAMES:
            return part
    raise ValueError(f"Could not infer official split from path: {path}")


def source_zone_dir_name(label_zone_dir_name: str) -> str:
    if len(label_zone_dir_name) < 2:
        raise ValueError(f"Unexpected zone directory name: {label_zone_dir_name}")
    return label_zone_dir_name[:1] + "S" + label_zone_dir_name[2:]


def parse_zone_info(zone_dir_name: str) -> tuple[str, str]:
    parts = zone_dir_name.split("_", 2)
    if len(parts) < 3:
        raise ValueError(f"Unexpected zone directory format: {zone_dir_name}")
    return parts[1], parts[2]


def clip_point(x: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, x))


def rasterize_annotations(
    annotations: list[dict[str, object]],
    tile_width: int,
    tile_height: int,
) -> tuple[Image.Image, dict[str, int], Counter]:
    mask = Image.new("L", (tile_width, tile_height), 0)
    draw = ImageDraw.Draw(mask)

    stats = {
        "annotation_count": len(annotations),
        "left_polygon_count": 0,
        "right_polygon_count": 0,
        "boundary_polygon_count": 0,
        "shape_full_count": 0,
        "shape_cut_count": 0,
        "shift_new_count": 0,
        "shift_removed_count": 0,
        "shift_updated_count": 0,
    }
    update_counter: Counter = Counter()

    for ann in annotations:
        points = ann.get("polygon.points", [])
        if not points:
            continue

        shape = ann.get("polygon.shape")
        shift = ann.get("polygon.shift")
        updates = ann.get("polygon.updates", [])

        if shape == 0:
            stats["shape_full_count"] += 1
        elif shape == 1:
            stats["shape_cut_count"] += 1

        if shift == 0:
            stats["shift_new_count"] += 1
        elif shift == 1:
            stats["shift_removed_count"] += 1
        elif shift == 2:
            stats["shift_updated_count"] += 1

        for update_value in updates:
            update_counter[int(update_value)] += 1

        xs = [float(p[0]) for p in points]
        ys = [float(p[1]) for p in points]
        if max(xs) < tile_width:
            side = "left"
            stats["left_polygon_count"] += 1
        elif min(xs) >= tile_width:
            side = "right"
            stats["right_polygon_count"] += 1
        else:
            side = "boundary"
            stats["boundary_polygon_count"] += 1

        place_on_right = side == "right" or (side == "boundary" and (sum(xs) / len(xs)) >= tile_width)
        local_points = []
        for x, y in zip(xs, ys):
            local_x = x - tile_width if place_on_right else x
            local_points.append(
                (
                    clip_point(local_x, 0.0, tile_width - 1.0),
                    clip_point(y, 0.0, tile_height - 1.0),
                )
            )
        draw.polygon(local_points, fill=255, outline=255)

    return mask, stats, update_counter


def assign_location_splits(
    records: list[dict[str, object]],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, str]:
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-8:
        raise ValueError("train/val/test ratios must sum to 1.0")

    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for record in records:
        grouped[str(record["location_key"])].append(record)

    category_to_locations: dict[int, list[str]] = defaultdict(list)
    for location_key, items in grouped.items():
        categories = {int(item["info_category"]) for item in items}
        category = sorted(categories)[0]
        category_to_locations[category].append(location_key)

    rng = random.Random(seed)
    assignments: dict[str, str] = {}

    for category, location_keys in sorted(category_to_locations.items()):
        rng.shuffle(location_keys)
        n = len(location_keys)
        n_test = int(round(n * test_ratio))
        n_val = int(round(n * val_ratio))
        if n >= 3:
            n_test = max(1, n_test)
            n_val = max(1, n_val)
        while n_test + n_val > max(0, n - 1):
            if n_test >= n_val and n_test > 0:
                n_test -= 1
            elif n_val > 0:
                n_val -= 1
            else:
                break
        n_train = n - n_val - n_test
        if n_train <= 0 and n > 0:
            if n_val >= n_test and n_val > 0:
                n_val -= 1
            elif n_test > 0:
                n_test -= 1
            n_train = n - n_val - n_test

        train_keys = location_keys[:n_train]
        val_keys = location_keys[n_train : n_train + n_val]
        test_keys = location_keys[n_train + n_val :]

        for key in train_keys:
            assignments[key] = "train"
        for key in val_keys:
            assignments[key] = "val"
        for key in test_keys:
            assignments[key] = "test"

    if len(assignments) != len(grouped):
        missing = sorted(set(grouped) - set(assignments))
        raise RuntimeError(f"Unassigned location keys: {missing[:10]}")
    return assignments


def write_split_files(output_root: Path, rows_by_split: dict[str, list[dict[str, object]]]) -> None:
    splits_dir = output_root / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    for split_name in SPLIT_NAMES:
        sample_ids = [str(row["pair_id"]) for row in rows_by_split[split_name]]
        sample_ids.sort()
        (splits_dir / f"{split_name}.txt").write_text("\n".join(sample_ids) + "\n", encoding="utf-8")


def write_manifest(output_root: Path, rows: list[dict[str, object]]) -> None:
    manifest_path = output_root / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in MANIFEST_FIELDS})


def save_summary(output_root: Path, rows: list[dict[str, object]]) -> None:
    summary = {
        "samples": len(rows),
        "unique_locations": len({str(row["location_key"]) for row in rows}),
        "split_counts": Counter(str(row["split"]) for row in rows),
        "official_split_counts": Counter(str(row["official_split"]) for row in rows),
        "category_counts": Counter(int(row["info_category"]) for row in rows),
        "year_a_counts": Counter(int(row["year_a"]) for row in rows),
    }

    changed_pixels = sum(int(row["changed_pixels"]) for row in rows)
    total_pixels = sum(int(row["total_pixels"]) for row in rows)
    summary["changed_pixels"] = changed_pixels
    summary["total_pixels"] = total_pixels
    summary["changed_ratio"] = changed_pixels / total_pixels if total_pixels else 0.0

    by_split: dict[str, dict[str, float]] = {}
    for split_name in SPLIT_NAMES:
        split_rows = [row for row in rows if row["split"] == split_name]
        split_changed = sum(int(row["changed_pixels"]) for row in split_rows)
        split_total = sum(int(row["total_pixels"]) for row in split_rows)
        by_split[split_name] = {
            "samples": len(split_rows),
            "changed_pixels": split_changed,
            "total_pixels": split_total,
            "changed_ratio": split_changed / split_total if split_total else 0.0,
            "unique_locations": len({str(row["location_key"]) for row in split_rows}),
        }
    summary["by_split"] = by_split

    (output_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def make_relative_symlink(target: Path, link_path: Path) -> None:
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.exists() or link_path.is_symlink():
        link_path.unlink()
    link_path.symlink_to(target)


def main() -> None:
    args = parse_args()
    raw_root = args.raw_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    pair_dir = output_root / "pair"
    label_dir = output_root / "label"
    pair_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    label_paths = sorted(raw_root.rglob("*.tif.json"))
    if args.limit > 0:
        label_paths = label_paths[: args.limit]

    rows: list[dict[str, object]] = []
    for label_path in tqdm(label_paths, desc="build-rawpair-dataset"):
        official_split = official_split_from_path(label_path)
        label_zone_dir = label_path.parent.name
        source_zone_dir = source_zone_dir_name(label_zone_dir)
        zone_code, zone_name = parse_zone_info(source_zone_dir)

        sample_id = sample_id_from_label_name(label_path.name)
        year_a = int(sample_id.split("_", 1)[0])
        year_b = year_a + 1
        location_key = sample_id.split("_", 1)[1]

        pair_source = raw_root / official_split / "원천데이터" / source_zone_dir / f"{sample_id}.tif"
        if not pair_source.exists():
            raise FileNotFoundError(f"Missing pair source for {label_path}: {pair_source}")

        data = json.loads(label_path.read_text(encoding="utf-8"))
        info = data["info"]
        images = data["images"]
        annotations = data.get("annotations", [])

        pair_width = int(images["images.width"])
        pair_height = int(images["images.height"])
        if pair_width % 2 != 0:
            raise ValueError(f"Unexpected odd pair width for {sample_id}: {pair_width}")
        tile_width = pair_width // 2
        tile_height = pair_height

        mask_image, mask_stats, update_counter = rasterize_annotations(annotations, tile_width, tile_height)
        mask_path = label_dir / f"{sample_id}.png"
        mask_image.save(mask_path)

        pair_link = pair_dir / f"{sample_id}.tif"
        make_relative_symlink(pair_source, pair_link)

        mask_arr = np.asarray(mask_image) > 0
        changed_pixels = int(mask_arr.sum())
        total_pixels = int(mask_arr.size)

        row: dict[str, object] = {
            "pair_id": sample_id,
            "split": "",
            "official_split": official_split,
            "year_a": year_a,
            "year_b": year_b,
            "year_gap": 1,
            "location_key": location_key,
            "zone_dir": source_zone_dir,
            "zone_code": zone_code,
            "zone_name": zone_name,
            "info_category": int(info["info.category"]),
            "pair_path": str(pair_link.relative_to(output_root)),
            "mask_path": str(mask_path.relative_to(output_root)),
            "pair_width": pair_width,
            "pair_height": pair_height,
            "tile_width": tile_width,
            "tile_height": tile_height,
            "changed_pixels": changed_pixels,
            "total_pixels": total_pixels,
            "changed_ratio": f"{changed_pixels / total_pixels:.8f}",
            "update_counts_json": json.dumps(dict(sorted(update_counter.items())), ensure_ascii=False),
            "raw_pair_rel": str(pair_source.relative_to(raw_root)),
            "raw_label_rel": str(label_path.relative_to(raw_root)),
            **mask_stats,
        }
        rows.append(row)

    location_assignments = assign_location_splits(
        records=rows,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    for row in rows:
        row["split"] = location_assignments[str(row["location_key"])]

    rows.sort(key=lambda row: (str(row["split"]), str(row["pair_id"])))
    rows_by_split = {split_name: [row for row in rows if row["split"] == split_name] for split_name in SPLIT_NAMES}

    write_split_files(output_root, rows_by_split)
    write_manifest(output_root, rows)
    save_summary(output_root, rows)

    print(f"Raw root: {raw_root}")
    print(f"Output root: {output_root}")
    print(f"Samples: {len(rows)}")
    print(f"Unique locations: {len(location_assignments)}")
    for split_name in SPLIT_NAMES:
        split_rows = rows_by_split[split_name]
        changed_pixels = sum(int(row["changed_pixels"]) for row in split_rows)
        total_pixels = sum(int(row["total_pixels"]) for row in split_rows)
        ratio = changed_pixels / total_pixels if total_pixels else 0.0
        print(
            f"{split_name}: samples={len(split_rows)} | "
            f"unique_locations={len({str(row['location_key']) for row in split_rows})} | "
            f"changed_ratio={ratio:.4%}"
        )


if __name__ == "__main__":
    main()
