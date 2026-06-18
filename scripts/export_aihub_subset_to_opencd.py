#!/usr/bin/env python3
"""
Export the corrected AIHub 5k subset into an Open-CD directory layout.

Input dataset layout:
  - pair/<pair_id>.tif        (side-by-side pair image)
  - label/<pair_id>.png       (binary mask)
  - splits/{train,val,test}.txt

Output layout:
  <output_root>/
    train/A/*.png
    train/B/*.png
    train/label/*.png
    val/A/*.png
    val/B/*.png
    val/label/*.png
    test/A/*.png
    test/B/*.png
    test/label/*.png

The export keeps the split identical to the thesis subset and writes a small
summary JSON for later sanity checks.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from PIL import Image
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_ROOT = REPO_ROOT / "datasets_cd" / "AIHub_urban_building_change_processed_baseline5k_v1"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "datasets_cd" / "AIHub_urban_building_change_processed_baseline5k_opencd_v1"


def read_split_ids(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Missing split file: {path}")
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def split_pair_image(image: Image.Image) -> tuple[Image.Image, Image.Image]:
    width, height = image.size
    if width % 2 != 0:
        raise ValueError(f"Expected even pair width, got {width}x{height}")
    tile_width = width // 2
    image_a = image.crop((0, 0, tile_width, height))
    image_b = image.crop((tile_width, 0, width, height))
    return image_a, image_b


def ensure_structure(output_root: Path) -> None:
    for split in ("train", "val", "test"):
        for subdir in ("A", "B", "label"):
            (output_root / split / subdir).mkdir(parents=True, exist_ok=True)


def export_split(input_root: Path, output_root: Path, split: str) -> dict[str, int]:
    ids = read_split_ids(input_root / "splits" / f"{split}.txt")
    pair_dir = input_root / "pair"
    label_dir = input_root / "label"

    out_a = output_root / split / "A"
    out_b = output_root / split / "B"
    out_label = output_root / split / "label"

    image_count = 0
    for sample_id in tqdm(ids, desc=f"Export {split}", leave=False):
        pair_path = pair_dir / f"{sample_id}.tif"
        if not pair_path.exists():
            raise FileNotFoundError(f"Missing pair image: {pair_path}")

        label_path = label_dir / f"{sample_id}.png"
        if not label_path.exists():
            raise FileNotFoundError(f"Missing label image: {label_path}")

        pair_image = Image.open(pair_path).convert("RGB")
        image_a, image_b = split_pair_image(pair_image)

        image_a.save(out_a / f"{sample_id}.png")
        image_b.save(out_b / f"{sample_id}.png")

        target_label = out_label / f"{sample_id}.png"
        if target_label.exists() or target_label.is_symlink():
            target_label.unlink()
        target_label.symlink_to(label_path.resolve())
        image_count += 1

    return {
        "samples": len(ids),
        "images_written": image_count * 2,
        "labels_linked": len(ids),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export AIHub thesis subset to Open-CD layout.")
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--force", action="store_true", help="Delete existing output root before export.")
    args = parser.parse_args()

    input_root = args.input_root.resolve()
    output_root = args.output_root.resolve()

    if args.force and output_root.exists():
        shutil.rmtree(output_root)

    ensure_structure(output_root)

    summary = {
        "input_root": str(input_root),
        "output_root": str(output_root),
        "splits": {},
    }
    for split in ("train", "val", "test"):
        summary["splits"][split] = export_split(input_root, output_root, split)

    (output_root / "export_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
