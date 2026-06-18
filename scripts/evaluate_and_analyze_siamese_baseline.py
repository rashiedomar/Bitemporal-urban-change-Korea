#!/usr/bin/env python3
"""
Evaluate a saved Siamese baseline checkpoint and write an error-analysis report.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(REPO_ROOT))

from train_siamese_baseline import (  # noqa: E402
    AIHubSiameseDataset,
    amp_autocast,
    build_model,
    compute_total_loss,
    estimate_pos_weight,
    load_torch_checkpoint,
    resolve_device,
)


def metrics_from_counts(tp: int, fp: int, fn: int, tn: int) -> dict[str, float]:
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    iou = tp / (tp + fp + fn + 1e-8)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
    }


def normalize_checkpoint_args(raw_args: dict[str, object]) -> dict[str, object]:
    normalized: dict[str, object] = {}
    for key, value in raw_args.items():
        if isinstance(value, Path):
            normalized[key] = str(value)
        else:
            normalized[key] = value
    return normalized


def infer_side_type(row: dict[str, str]) -> str:
    left = int(row.get("left_polygon_count", 0) or 0)
    right = int(row.get("right_polygon_count", 0) or 0)
    if left > 0 and right > 0:
        return "mixed"
    if left > 0:
        return "left_only"
    if right > 0:
        return "right_only"
    return "none"


def load_manifest(dataset_root: Path) -> dict[str, dict[str, str]]:
    manifest_path = dataset_root / "manifest.csv"
    if not manifest_path.exists():
        by_id: dict[str, dict[str, str]] = {}
        splits_dir = dataset_root / "splits"
        for split_name in ("train", "val", "test"):
            split_path = splits_dir / f"{split_name}.txt"
            if not split_path.exists():
                continue
            ids = [line.strip() for line in split_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            for sample_id in ids:
                by_id[sample_id] = {
                    "pair_id": sample_id,
                    "split": split_name,
                    "year_a": "0",
                    "year_b": "0",
                    "year_gap": "0",
                    "zone_code": "GEN",
                    "zone_name": "Generic",
                    "location_key": sample_id,
                    "annotation_count": "0",
                    "left_polygon_count": "0",
                    "right_polygon_count": "0",
                    "boundary_polygon_count": "0",
                }
        if by_id:
            return by_id
        raise FileNotFoundError(f"Missing manifest and usable split files under: {dataset_root}")

    by_id: dict[str, dict[str, str]] = {}
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            by_id[row["pair_id"]] = row
    return by_id


def build_dataset(
    dataset_root: Path,
    split: str,
    crop_size: int,
    eval_mode: str,
) -> AIHubSiameseDataset:
    return AIHubSiameseDataset(
        dataset_root=dataset_root,
        split=split,
        crop_size=crop_size,
        augment=False,
        eval_mode=eval_mode,
    )


def build_loader(dataset: AIHubSiameseDataset, batch_size: int, num_workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def evaluate_split(
    model,
    loader: DataLoader,
    criterion,
    device: torch.device,
    threshold: float,
    use_amp: bool,
    manifest_by_id: dict[str, dict[str, str]],
) -> tuple[dict[str, float], list[dict[str, object]]]:
    model.eval()
    total_loss = 0.0
    agg_tp = agg_fp = agg_fn = agg_tn = 0
    sample_rows: list[dict[str, object]] = []

    with torch.no_grad():
        for image_a, image_b, mask, sample_ids in tqdm(loader, desc="eval", leave=False):
            image_a = image_a.to(device, non_blocking=True)
            image_b = image_b.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)

            with amp_autocast(use_amp):
                model_output = model(image_a, image_b)
                loss, logits = compute_total_loss(
                    model_output,
                    mask,
                    change_criterion=criterion["change"],
                    boundary_criterion=criterion["boundary"],
                    boundary_loss_weight=criterion["boundary_weight"],
                    dice_loss_weight=criterion["dice_weight"],
                )

            total_loss += float(loss.item())

            probs = torch.sigmoid(logits)
            pred = probs >= threshold
            target = mask >= 0.5

            pred_flat = pred.reshape(pred.shape[0], -1)
            target_flat = target.reshape(target.shape[0], -1)
            tp = (pred_flat & target_flat).sum(dim=1).cpu().numpy().astype(np.int64)
            fp = (pred_flat & ~target_flat).sum(dim=1).cpu().numpy().astype(np.int64)
            fn = ((~pred_flat) & target_flat).sum(dim=1).cpu().numpy().astype(np.int64)
            tn = ((~pred_flat) & (~target_flat)).sum(dim=1).cpu().numpy().astype(np.int64)

            for idx, sample_id in enumerate(sample_ids):
                sample_tp = int(tp[idx])
                sample_fp = int(fp[idx])
                sample_fn = int(fn[idx])
                sample_tn = int(tn[idx])
                stats = metrics_from_counts(sample_tp, sample_fp, sample_fn, sample_tn)
                num_pixels = sample_tp + sample_fp + sample_fn + sample_tn
                gt_pixels = sample_tp + sample_fn
                pred_pixels = sample_tp + sample_fp
                row = {
                    "pair_id": sample_id,
                    "split": manifest_by_id[sample_id]["split"],
                    "year_a": int(manifest_by_id[sample_id]["year_a"]),
                    "year_b": int(manifest_by_id[sample_id]["year_b"]),
                    "year_gap": int(manifest_by_id[sample_id]["year_gap"]),
                    "zone_code": manifest_by_id[sample_id]["zone_code"],
                    "zone_name": manifest_by_id[sample_id]["zone_name"],
                    "location_key": manifest_by_id[sample_id]["location_key"],
                    "annotation_count": int(manifest_by_id[sample_id].get("annotation_count", 0) or 0),
                    "left_polygon_count": int(manifest_by_id[sample_id].get("left_polygon_count", 0) or 0),
                    "right_polygon_count": int(manifest_by_id[sample_id].get("right_polygon_count", 0) or 0),
                    "boundary_polygon_count": int(manifest_by_id[sample_id].get("boundary_polygon_count", 0) or 0),
                    "side_type": infer_side_type(manifest_by_id[sample_id]),
                    "tp": sample_tp,
                    "fp": sample_fp,
                    "fn": sample_fn,
                    "tn": sample_tn,
                    "num_pixels": num_pixels,
                    "gt_pixels": gt_pixels,
                    "pred_pixels": pred_pixels,
                    "gt_ratio": gt_pixels / num_pixels if num_pixels else 0.0,
                    "pred_ratio": pred_pixels / num_pixels if num_pixels else 0.0,
                    "fp_over_pred": sample_fp / pred_pixels if pred_pixels else 0.0,
                    "fn_over_gt": sample_fn / gt_pixels if gt_pixels else 0.0,
                    **stats,
                }
                sample_rows.append(row)

                agg_tp += sample_tp
                agg_fp += sample_fp
                agg_fn += sample_fn
                agg_tn += sample_tn

    metrics = metrics_from_counts(agg_tp, agg_fp, agg_fn, agg_tn)
    metrics["loss"] = total_loss / max(1, len(loader))
    return metrics, sample_rows


def evaluate_thresholds(
    model,
    loader: DataLoader,
    criterion,
    device: torch.device,
    thresholds: list[float],
    use_amp: bool,
) -> list[dict[str, float]]:
    counts = {
        threshold: {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        for threshold in thresholds
    }

    model.eval()
    with torch.no_grad():
        for image_a, image_b, mask, _ in tqdm(loader, desc="threshold-sweep", leave=False):
            image_a = image_a.to(device, non_blocking=True)
            image_b = image_b.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)

            with amp_autocast(use_amp):
                model_output = model(image_a, image_b)
                _loss, logits = compute_total_loss(
                    model_output,
                    mask,
                    change_criterion=criterion["change"],
                    boundary_criterion=criterion["boundary"],
                    boundary_loss_weight=criterion["boundary_weight"],
                    dice_loss_weight=criterion["dice_weight"],
                )
                probs = torch.sigmoid(logits)

            target = mask >= 0.5
            for threshold in thresholds:
                pred = probs >= threshold
                counts[threshold]["tp"] += int((pred & target).sum().item())
                counts[threshold]["fp"] += int((pred & ~target).sum().item())
                counts[threshold]["fn"] += int((~pred & target).sum().item())
                counts[threshold]["tn"] += int((~pred & ~target).sum().item())

    rows: list[dict[str, float]] = []
    for threshold in thresholds:
        metrics = metrics_from_counts(
            counts[threshold]["tp"],
            counts[threshold]["fp"],
            counts[threshold]["fn"],
            counts[threshold]["tn"],
        )
        rows.append({"threshold": threshold, **metrics})
    return rows


def aggregate_rows(rows: list[dict[str, object]], key_names: list[str]) -> list[dict[str, object]]:
    grouped: dict[tuple[object, ...], dict[str, object]] = {}
    for row in rows:
        key = tuple(row[name] for name in key_names)
        if key not in grouped:
            grouped[key] = {name: row[name] for name in key_names}
            grouped[key].update({"samples": 0, "tp": 0, "fp": 0, "fn": 0, "tn": 0, "gt_pixels": 0, "pred_pixels": 0})
        grouped[key]["samples"] += 1
        grouped[key]["tp"] += int(row["tp"])
        grouped[key]["fp"] += int(row["fp"])
        grouped[key]["fn"] += int(row["fn"])
        grouped[key]["tn"] += int(row["tn"])
        grouped[key]["gt_pixels"] += int(row["gt_pixels"])
        grouped[key]["pred_pixels"] += int(row["pred_pixels"])

    aggregated_rows: list[dict[str, object]] = []
    for grouped_row in grouped.values():
        metrics = metrics_from_counts(
            int(grouped_row["tp"]),
            int(grouped_row["fp"]),
            int(grouped_row["fn"]),
            int(grouped_row["tn"]),
        )
        aggregated_rows.append(
            {
                **grouped_row,
                **metrics,
                "gt_ratio": grouped_row["gt_pixels"] / (
                    grouped_row["tp"] + grouped_row["fp"] + grouped_row["fn"] + grouped_row["tn"] + 1e-8
                ),
                "pred_ratio": grouped_row["pred_pixels"] / (
                    grouped_row["tp"] + grouped_row["fp"] + grouped_row["fn"] + grouped_row["tn"] + 1e-8
                ),
            }
        )
    aggregated_rows.sort(key=lambda row: tuple(row[name] for name in key_names))
    return aggregated_rows


def size_bin(gt_ratio: float) -> str:
    if gt_ratio < 0.05:
        return "<5%"
    if gt_ratio < 0.10:
        return "5-10%"
    if gt_ratio < 0.20:
        return "10-20%"
    return ">=20%"


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not fieldnames:
        if not rows:
            raise ValueError(f"No rows to write for {path}")
        fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def tensor_to_uint8_image(tensor: torch.Tensor) -> np.ndarray:
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
    arr = tensor.detach().cpu().numpy()
    arr = (arr * std) + mean
    arr = np.clip(arr, 0.0, 1.0)
    arr = (arr.transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
    return arr


def overlay_mask(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float = 0.5) -> np.ndarray:
    base = image.astype(np.float32).copy()
    color_arr = np.asarray(color, dtype=np.float32)
    mask_bool = mask.astype(bool)
    base[mask_bool] = (1.0 - alpha) * base[mask_bool] + alpha * color_arr
    return np.clip(base, 0, 255).astype(np.uint8)


def labeled_tile(image: np.ndarray, label: str) -> Image.Image:
    tile = Image.fromarray(image)
    canvas = Image.new("RGB", (tile.width, tile.height + 28), (255, 255, 255))
    canvas.paste(tile, (0, 28))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), label, fill=(0, 0, 0))
    return canvas


def mask_to_rgb(mask: np.ndarray) -> np.ndarray:
    tile = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    tile[mask.astype(bool)] = (255, 255, 255)
    return tile


def make_panel(
    image_a: np.ndarray,
    image_b: np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    title: str,
    subtitle: str,
) -> Image.Image:
    tiles = [
        labeled_tile(image_a, "Image A"),
        labeled_tile(image_b, "Image B"),
        labeled_tile(mask_to_rgb(gt_mask), "GT"),
        labeled_tile(mask_to_rgb(pred_mask), "Prediction"),
    ]

    tile_w, tile_h = tiles[0].size
    header_h = 56
    cols = 4
    panel = Image.new("RGB", (tile_w * cols, header_h + tile_h), (255, 255, 255))
    draw = ImageDraw.Draw(panel)
    draw.text((12, 10), title, fill=(0, 0, 0))
    draw.text((12, 30), subtitle, fill=(0, 0, 0))

    for idx, tile in enumerate(tiles):
        panel.paste(tile, (idx * tile_w, header_h))
    return panel


def load_training_rows(metrics_csv_path: Path) -> list[dict[str, str]]:
    with metrics_csv_path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save_training_curves(training_rows: list[dict[str, str]], best_epoch: int, output_path: Path) -> None:
    epochs = [int(row["epoch"]) for row in training_rows]
    train_loss = [float(row["train_loss"]) for row in training_rows]
    val_loss = [float(row["val_loss"]) for row in training_rows]
    val_precision = [float(row["val_precision"]) for row in training_rows]
    val_recall = [float(row["val_recall"]) for row in training_rows]
    val_f1 = [float(row["val_f1"]) for row in training_rows]
    val_iou = [float(row["val_iou"]) for row in training_rows]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)

    axes[0].plot(epochs, train_loss, label="Train loss", color="#1f77b4", linewidth=2)
    axes[0].plot(epochs, val_loss, label="Val loss", color="#d62728", linewidth=2)
    axes[0].axvline(best_epoch, color="#444444", linestyle="--", linewidth=1.5, label=f"Best epoch {best_epoch}")
    axes[0].set_title("Loss Curves")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend()

    axes[1].plot(epochs, val_precision, label="Val precision", linewidth=2)
    axes[1].plot(epochs, val_recall, label="Val recall", linewidth=2)
    axes[1].plot(epochs, val_f1, label="Val F1", linewidth=2)
    axes[1].plot(epochs, val_iou, label="Val IoU", linewidth=2)
    axes[1].axvline(best_epoch, color="#444444", linestyle="--", linewidth=1.5)
    axes[1].set_title("Validation Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(loc="lower right")

    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_threshold_curve(threshold_rows: list[dict[str, float]], output_path: Path) -> None:
    thresholds = [float(row["threshold"]) for row in threshold_rows]
    precision = [float(row["precision"]) for row in threshold_rows]
    recall = [float(row["recall"]) for row in threshold_rows]
    f1 = [float(row["f1"]) for row in threshold_rows]
    iou = [float(row["iou"]) for row in threshold_rows]
    best_idx = int(np.argmax(f1))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    ax.plot(thresholds, precision, label="Val precision", linewidth=2)
    ax.plot(thresholds, recall, label="Val recall", linewidth=2)
    ax.plot(thresholds, f1, label="Val F1", linewidth=2.4)
    ax.plot(thresholds, iou, label="Val IoU", linewidth=2)
    ax.scatter([thresholds[best_idx]], [f1[best_idx]], color="#d62728", zorder=3)
    ax.annotate(
        f"best={thresholds[best_idx]:.2f}\nF1={f1[best_idx]:.3f}",
        (thresholds[best_idx], f1[best_idx]),
        xytext=(10, -5),
        textcoords="offset points",
    )
    ax.set_title("Validation Threshold Sweep")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left")
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_bar_figure(
    rows: list[dict[str, object]],
    labels: list[str],
    values: list[float],
    output_path: Path,
    title: str,
    ylabel: str,
    color: str = "#4e79a7",
    annotate: bool = True,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.1), 5), constrained_layout=True)
    bars = ax.bar(range(len(labels)), values, color=color)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0.0, max(1.0, max(values) * 1.15 if values else 1.0))
    ax.grid(True, axis="y", alpha=0.25)
    if annotate:
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.01,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def create_contact_sheet(image_paths: list[Path], output_path: Path, columns: int = 2, spacing: int = 16) -> None:
    if not image_paths:
        return
    images = [Image.open(path).convert("RGB") for path in image_paths]
    widths = [img.width for img in images]
    heights = [img.height for img in images]
    cell_w = max(widths)
    cell_h = max(heights)
    rows = (len(images) + columns - 1) // columns
    sheet = Image.new(
        "RGB",
        (
            columns * cell_w + (columns + 1) * spacing,
            rows * cell_h + (rows + 1) * spacing,
        ),
        (255, 255, 255),
    )
    for idx, image in enumerate(images):
        row = idx // columns
        col = idx % columns
        x = spacing + col * (cell_w + spacing)
        y = spacing + row * (cell_h + spacing)
        sheet.paste(image, (x, y))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)


def save_qualitative_examples(
    model,
    dataset: AIHubSiameseDataset,
    device: torch.device,
    threshold: float,
    use_amp: bool,
    selected_rows: list[dict[str, object]],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    id_to_index = {sample["id"]: idx for idx, sample in enumerate(dataset.samples)}
    saved_paths: list[Path] = []

    model.eval()
    with torch.no_grad():
        for row in selected_rows:
            pair_id = str(row["pair_id"])
            index = id_to_index[pair_id]
            image_a, image_b, mask, _ = dataset[index]
            model_output = model(image_a.unsqueeze(0).to(device), image_b.unsqueeze(0).to(device))
            logits = model_output[0] if isinstance(model_output, (tuple, list)) else (
                model_output["change_logits"] if isinstance(model_output, dict) else model_output
            )
            if logits.shape[-2:] != mask.unsqueeze(0).shape[-2:]:
                logits = torch.nn.functional.interpolate(
                    logits, size=mask.unsqueeze(0).shape[-2:], mode="bilinear", align_corners=False
                )
            probs = torch.sigmoid(logits)
            pred_mask = (probs >= threshold).squeeze().detach().cpu().numpy().astype(bool)
            gt_mask = (mask.squeeze().numpy() >= 0.5)
            image_a_u8 = tensor_to_uint8_image(image_a)
            image_b_u8 = tensor_to_uint8_image(image_b)
            title = f"{pair_id}"
            subtitle = (
                f"zone={row['zone_code']} {row['zone_name']} | years={row['year_a']}->{row['year_b']} | "
                f"side={row['side_type']} | f1={row['f1']:.4f} p={row['precision']:.4f} r={row['recall']:.4f}"
            )
            panel = make_panel(image_a_u8, image_b_u8, gt_mask, pred_mask, title, subtitle)
            out_name = f"{pair_id}.png"
            out_path = output_dir / out_name
            panel.save(out_path)
            saved_paths.append(out_path)
    create_contact_sheet(saved_paths, output_dir / "_contact_sheet.png", columns=2)


def markdown_table(rows: list[dict[str, object]], columns: list[tuple[str, str]], limit: int | None = None) -> str:
    if limit is not None:
        rows = rows[:limit]
    header = "| " + " | ".join(label for _key, label in columns) + " |"
    divider = "| " + " | ".join("---" for _ in columns) + " |"
    body_lines = []
    for row in rows:
        values = []
        for key, _label in columns:
            value = row[key]
            if isinstance(value, float):
                if abs(value) >= 1000 or value.is_integer():
                    values.append(f"{value:.0f}")
                else:
                    values.append(f"{value:.4f}")
            else:
                values.append(str(value))
        body_lines.append("| " + " | ".join(values) + " |")
    return "\n".join([header, divider, *body_lines])


def select_unique_rows(rows: list[dict[str, object]], sort_key, reverse: bool, limit: int) -> list[dict[str, object]]:
    selected: list[dict[str, object]] = []
    seen: set[str] = set()
    for row in sorted(rows, key=sort_key, reverse=reverse):
        pair_id = str(row["pair_id"])
        if pair_id in seen:
            continue
        selected.append(row)
        seen.add(pair_id)
        if len(selected) >= limit:
            break
    return selected


def write_report(
    path: Path,
    run_name: str,
    dataset_root: Path,
    checkpoint_path: Path,
    training_rows: list[dict[str, str]],
    checkpoint_epoch: int,
    checkpoint_val_metrics: dict[str, float],
    test_metrics: dict[str, float],
    threshold_rows: list[dict[str, float]],
    best_threshold_row: dict[str, float],
    test_best_threshold_metrics: dict[str, float],
    zone_rows: list[dict[str, object]],
    year_rows: list[dict[str, object]],
    side_rows: list[dict[str, object]],
    size_rows: list[dict[str, object]],
    best_rows: list[dict[str, object]],
    worst_rows: list[dict[str, object]],
    fn_rows: list[dict[str, object]],
    fp_rows: list[dict[str, object]],
    zero_gt_count: int,
    total_test_samples: int,
    eval_mode_label: str,
    crop_size: int,
) -> None:
    best_training_row = max(training_rows, key=lambda row: float(row["val_f1"]))
    last_training_row = training_rows[-1]
    report = f"""# Siamese Baseline Evaluation and Error Analysis

## Run

- Run name: `{run_name}`
- Dataset root: `{dataset_root}`
- Best checkpoint: `{checkpoint_path}`
- Best validation epoch from training: `{best_training_row['epoch']}` with `val_f1={float(best_training_row['val_f1']):.4f}`
- Checkpoint epoch actually loaded: `{checkpoint_epoch}`
- Evaluation mode used for this report: `{eval_mode_label}`
- Key figures:
  - `analysis/figures/training_curves.png`
  - `analysis/figures/val_threshold_sweep.png`
  - `analysis/figures/f1_by_zone.png`
  - `analysis/figures/f1_by_year_pair.png`
  - `analysis/figures/f1_by_side_type.png`

## Test Metrics at Training Threshold 0.50

- Test F1: `{test_metrics['f1']:.4f}`
- Test IoU: `{test_metrics['iou']:.4f}`
- Test precision: `{test_metrics['precision']:.4f}`
- Test recall: `{test_metrics['recall']:.4f}`
- Test loss: `{test_metrics['loss']:.4f}`
- Pixel counts: `tp={int(test_metrics['tp'])}`, `fp={int(test_metrics['fp'])}`, `fn={int(test_metrics['fn'])}`, `tn={int(test_metrics['tn'])}`

## Validation Threshold Sweep

The baseline was trained and validated with a fixed threshold of `0.50`. Because the validation curve shows high recall and weak precision, a threshold sweep was run on the validation split to check calibration.

{markdown_table(threshold_rows, [('threshold', 'Threshold'), ('f1', 'Val F1'), ('iou', 'Val IoU'), ('precision', 'Val Precision'), ('recall', 'Val Recall')])}

Best validation threshold from the sweep: `{best_threshold_row['threshold']:.2f}` with `val_f1={best_threshold_row['f1']:.4f}`.

## Test Metrics at Best Validation Threshold

- Threshold: `{best_threshold_row['threshold']:.2f}`
- Test F1: `{test_best_threshold_metrics['f1']:.4f}`
- Test IoU: `{test_best_threshold_metrics['iou']:.4f}`
- Test precision: `{test_best_threshold_metrics['precision']:.4f}`
- Test recall: `{test_best_threshold_metrics['recall']:.4f}`

## Training Behavior

- Best validation epoch: `{best_training_row['epoch']}` with `val_f1={float(best_training_row['val_f1']):.4f}`, `val_iou={float(best_training_row['val_iou']):.4f}`, `val_precision={float(best_training_row['val_precision']):.4f}`, `val_recall={float(best_training_row['val_recall']):.4f}`
- Final training epoch: `{last_training_row['epoch']}` with `val_f1={float(last_training_row['val_f1']):.4f}`, `val_iou={float(last_training_row['val_iou']):.4f}`, `val_precision={float(last_training_row['val_precision']):.4f}`, `val_recall={float(last_training_row['val_recall']):.4f}`
- Validation F1 dropped by `{float(best_training_row['val_f1']) - float(last_training_row['val_f1']):.4f}` from the best epoch to the last epoch, which suggests the 100-epoch baseline kept training past its best validation point.

## Breakdown by Year Pair

{markdown_table(year_rows, [('year_a', 'Year A'), ('year_b', 'Year B'), ('samples', 'Samples'), ('f1', 'F1'), ('iou', 'IoU'), ('precision', 'Precision'), ('recall', 'Recall'), ('gt_ratio', 'GT Ratio'), ('pred_ratio', 'Pred Ratio')])}

## Breakdown by Zone

{markdown_table(zone_rows, [('zone_code', 'Zone'), ('zone_name', 'Zone Name'), ('samples', 'Samples'), ('f1', 'F1'), ('iou', 'IoU'), ('precision', 'Precision'), ('recall', 'Recall'), ('gt_ratio', 'GT Ratio'), ('pred_ratio', 'Pred Ratio')])}

## Breakdown by Label Side Type

{markdown_table(side_rows, [('side_type', 'Side Type'), ('samples', 'Samples'), ('f1', 'F1'), ('iou', 'IoU'), ('precision', 'Precision'), ('recall', 'Recall'), ('gt_ratio', 'GT Ratio'), ('pred_ratio', 'Pred Ratio')])}

## Breakdown by Change Density

{markdown_table(size_rows, [('change_bin', 'GT Change Bin'), ('samples', 'Samples'), ('f1', 'F1'), ('iou', 'IoU'), ('precision', 'Precision'), ('recall', 'Recall'), ('gt_ratio', 'GT Ratio'), ('pred_ratio', 'Pred Ratio')])}

## Main Error Patterns

1. The baseline is recall-heavy. At threshold `0.50`, recall is much higher than precision on both validation and test. This means it tends to over-predict changed areas.
2. The threshold sweep is important. If the best-validation threshold produces a materially better test F1, then the raw model is not badly useless; it is just poorly calibrated at the default threshold.
3. The gap between best epoch and final epoch shows that early stopping or checkpoint selection matters for this dataset.
4. Dataset-specific breakdown still matters. If a dataset exposes useful metadata such as scene type or temporal grouping, those subsets should be checked instead of relying only on one global score.
5. Zone and year-pair breakdowns can help define the next model iteration. If some subsets have weaker precision or weaker boundary localization, those are good targets for an alignment-aware and boundary-aware follow-up model.

## Best Samples by F1

{markdown_table(best_rows, [('pair_id', 'Pair ID'), ('zone_code', 'Zone'), ('year_a', 'Year A'), ('year_b', 'Year B'), ('side_type', 'Side Type'), ('f1', 'F1'), ('precision', 'Precision'), ('recall', 'Recall'), ('gt_ratio', 'GT Ratio'), ('pred_ratio', 'Pred Ratio')], limit=10)}

Qualitative panels are saved under `analysis/qualitative/best_f1`.

## Worst Samples by F1

{markdown_table(worst_rows, [('pair_id', 'Pair ID'), ('zone_code', 'Zone'), ('year_a', 'Year A'), ('year_b', 'Year B'), ('side_type', 'Side Type'), ('f1', 'F1'), ('precision', 'Precision'), ('recall', 'Recall'), ('gt_ratio', 'GT Ratio'), ('pred_ratio', 'Pred Ratio')], limit=10)}

Qualitative panels are saved under `analysis/qualitative/worst_f1`.

## Highest False-Negative Rate Samples

{markdown_table(fn_rows, [('pair_id', 'Pair ID'), ('zone_code', 'Zone'), ('year_a', 'Year A'), ('year_b', 'Year B'), ('side_type', 'Side Type'), ('fn_over_gt', 'FN / GT'), ('f1', 'F1'), ('precision', 'Precision'), ('recall', 'Recall')], limit=10)}

Qualitative panels are saved under `analysis/qualitative/high_fn`.

## Highest False-Positive Share Samples

{markdown_table(fp_rows, [('pair_id', 'Pair ID'), ('zone_code', 'Zone'), ('year_a', 'Year A'), ('year_b', 'Year B'), ('side_type', 'Side Type'), ('fp_over_pred', 'FP / Pred'), ('f1', 'F1'), ('precision', 'Precision'), ('recall', 'Recall')], limit=10)}

Qualitative panels are saved under `analysis/qualitative/high_fp`.

## Notes

- Evaluation mode here is `{eval_mode_label}` with `crop_size={crop_size}`.
- `analysis/qualitative/*/_contact_sheet.png` provides quick slide-ready summaries of each qualitative category.
- `{zero_gt_count} / {total_test_samples}` test samples (`{zero_gt_count / total_test_samples:.2%}`) have zero ground-truth changed pixels in the evaluation mask.
- The current target mask is taken directly from the dataset label files used for this run.
"""
    path.write_text(report, encoding="utf-8")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate and analyze a saved Siamese baseline run.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-name", type=str, default="checkpoint_best.pt")
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument(
        "--eval-mode-override",
        choices=["center_crop", "resize", "full"],
        default="",
        help="Override the checkpoint eval mode for evaluation and analysis.",
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--qualitative-count", type=int, default=8)
    return parser


def main() -> None:
    args = build_argparser().parse_args()

    run_dir = args.run_dir.resolve()
    checkpoint_path = run_dir / args.checkpoint_name
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

    device = resolve_device(args.device)
    checkpoint = load_torch_checkpoint(checkpoint_path, map_location=device)
    checkpoint_args = normalize_checkpoint_args(checkpoint.get("args", {}))

    dataset_root = Path(args.dataset_root or checkpoint_args.get("dataset_root")).resolve()
    crop_size = int(checkpoint_args.get("crop_size", 512))
    base_channels = int(checkpoint_args.get("base_channels", 32))
    model_name = str(checkpoint_args.get("model", "siamese_unet"))
    eval_mode = args.eval_mode_override or str(checkpoint_args.get("eval_mode", "center_crop"))
    pos_weight_setting = checkpoint_args.get("pos_weight", "auto")
    pos_weight_masks = int(checkpoint_args.get("pos_weight_masks", 500))
    boundary_loss_weight = float(checkpoint_args.get("boundary_loss_weight", 0.0))
    dice_loss_weight = float(checkpoint_args.get("dice_loss_weight", 0.0))
    disable_alignment = bool(checkpoint_args.get("disable_alignment", False))
    disable_context = bool(checkpoint_args.get("disable_context", False))
    disable_scene_gate = bool(checkpoint_args.get("disable_scene_gate", False))
    disable_boundary_head = bool(checkpoint_args.get("disable_boundary_head", False))
    use_amp = bool(checkpoint_args.get("amp", False)) and device.type == "cuda"

    if eval_mode == "full" and args.batch_size != 1:
        raise ValueError("--eval-mode-override full requires --batch-size 1")

    model = build_model(
        model_name,
        in_channels=3,
        n_classes=1,
        base_channels=base_channels,
        disable_alignment=disable_alignment,
        disable_context=disable_context,
        disable_scene_gate=disable_scene_gate,
        disable_boundary_head=disable_boundary_head,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_dataset = build_dataset(dataset_root, "test", crop_size=crop_size, eval_mode=eval_mode)
    val_dataset = build_dataset(dataset_root, "val", crop_size=crop_size, eval_mode=eval_mode)
    manifest_by_id = load_manifest(dataset_root)

    test_loader = build_loader(test_dataset, batch_size=args.batch_size, num_workers=args.num_workers)
    val_loader = build_loader(val_dataset, batch_size=args.batch_size, num_workers=args.num_workers)

    if pos_weight_setting == "auto":
        train_dataset = build_dataset(dataset_root, "train", crop_size=crop_size, eval_mode=eval_mode)
        pos_weight_value = estimate_pos_weight(dataset_root, train_dataset.ids, pos_weight_masks)
    else:
        pos_weight_value = float(pos_weight_setting)
    criterion = {
        "change": nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_value], device=device)),
        "boundary": nn.BCEWithLogitsLoss(),
        "boundary_weight": 0.0 if disable_boundary_head else boundary_loss_weight,
        "dice_weight": dice_loss_weight,
    }

    test_metrics, test_sample_rows = evaluate_split(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
        threshold=args.threshold,
        use_amp=use_amp,
        manifest_by_id=manifest_by_id,
    )
    save_json(run_dir / "test_metrics.json", test_metrics)

    thresholds = [round(x, 2) for x in np.arange(0.10, 0.95, 0.05).tolist()]
    threshold_rows = evaluate_thresholds(
        model=model,
        loader=val_loader,
        criterion=criterion,
        device=device,
        thresholds=thresholds,
        use_amp=use_amp,
    )
    best_threshold_row = max(threshold_rows, key=lambda row: row["f1"])
    write_csv(run_dir / "analysis" / "val_threshold_sweep.csv", threshold_rows)

    test_best_threshold_metrics, _ = evaluate_split(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
        threshold=float(best_threshold_row["threshold"]),
        use_amp=use_amp,
        manifest_by_id=manifest_by_id,
    )
    save_json(run_dir / "analysis" / "test_metrics_best_val_threshold.json", test_best_threshold_metrics)

    for row in test_sample_rows:
        row["change_bin"] = size_bin(float(row["gt_ratio"]))

    write_csv(run_dir / "analysis" / "test_sample_metrics.csv", test_sample_rows)
    zone_rows = aggregate_rows(test_sample_rows, ["zone_code", "zone_name"])
    year_rows = aggregate_rows(test_sample_rows, ["year_a", "year_b", "year_gap"])
    side_rows = aggregate_rows(test_sample_rows, ["side_type"])
    size_rows = aggregate_rows(test_sample_rows, ["change_bin"])
    year_pair_rows = []
    for row in year_rows:
        row_copy = dict(row)
        row_copy["year_pair"] = f"{row_copy['year_a']}->{row_copy['year_b']}"
        year_pair_rows.append(row_copy)
    size_rows.sort(key=lambda row: {"<5%": 0, "5-10%": 1, "10-20%": 2, ">=20%": 3}[str(row["change_bin"])])
    zone_rows.sort(key=lambda row: row["f1"])
    year_pair_rows.sort(key=lambda row: (row["year_a"], row["year_b"]))
    side_rows.sort(key=lambda row: str(row["side_type"]))

    write_csv(run_dir / "analysis" / "test_zone_metrics.csv", zone_rows)
    write_csv(run_dir / "analysis" / "test_year_pair_metrics.csv", year_pair_rows)
    write_csv(run_dir / "analysis" / "test_side_type_metrics.csv", side_rows)
    write_csv(run_dir / "analysis" / "test_change_bin_metrics.csv", size_rows)

    best_rows = select_unique_rows(
        [row for row in test_sample_rows if int(row["gt_pixels"]) > 0],
        sort_key=lambda row: (row["f1"], row["gt_pixels"]),
        reverse=True,
        limit=args.qualitative_count,
    )
    worst_rows = select_unique_rows(test_sample_rows, sort_key=lambda row: (row["f1"], row["gt_pixels"]), reverse=False, limit=args.qualitative_count)
    fn_rows = select_unique_rows(test_sample_rows, sort_key=lambda row: (row["fn_over_gt"], -row["f1"], row["gt_pixels"]), reverse=True, limit=args.qualitative_count)
    fp_candidate_rows = [row for row in test_sample_rows if int(row["pred_pixels"]) > 0]
    fp_rows = select_unique_rows(fp_candidate_rows, sort_key=lambda row: (row["fp_over_pred"], -row["f1"], row["pred_pixels"]), reverse=True, limit=args.qualitative_count)
    zero_gt_rows = [row for row in test_sample_rows if int(row["gt_pixels"]) == 0]
    write_csv(
        run_dir / "analysis" / "test_zero_gt_samples.csv",
        zero_gt_rows,
        fieldnames=list(test_sample_rows[0].keys()),
    )

    save_qualitative_examples(
        model=model,
        dataset=test_dataset,
        device=device,
        threshold=args.threshold,
        use_amp=use_amp,
        selected_rows=best_rows,
        output_dir=run_dir / "analysis" / "qualitative" / "best_f1",
    )
    save_qualitative_examples(
        model=model,
        dataset=test_dataset,
        device=device,
        threshold=args.threshold,
        use_amp=use_amp,
        selected_rows=worst_rows,
        output_dir=run_dir / "analysis" / "qualitative" / "worst_f1",
    )
    save_qualitative_examples(
        model=model,
        dataset=test_dataset,
        device=device,
        threshold=args.threshold,
        use_amp=use_amp,
        selected_rows=fn_rows,
        output_dir=run_dir / "analysis" / "qualitative" / "high_fn",
    )
    save_qualitative_examples(
        model=model,
        dataset=test_dataset,
        device=device,
        threshold=args.threshold,
        use_amp=use_amp,
        selected_rows=fp_rows,
        output_dir=run_dir / "analysis" / "qualitative" / "high_fp",
    )

    metrics_csv_path = run_dir / "metrics.csv"
    training_rows = load_training_rows(metrics_csv_path)
    best_training_row = max(training_rows, key=lambda row: float(row["val_f1"]))
    figures_dir = run_dir / "analysis" / "figures"
    save_training_curves(training_rows, int(best_training_row["epoch"]), figures_dir / "training_curves.png")
    save_threshold_curve(threshold_rows, figures_dir / "val_threshold_sweep.png")
    save_bar_figure(
        zone_rows,
        [f"{row['zone_code']}" for row in zone_rows],
        [float(row["f1"]) for row in zone_rows],
        figures_dir / "f1_by_zone.png",
        title="Test F1 by Zone",
        ylabel="F1",
    )
    save_bar_figure(
        year_pair_rows,
        [str(row["year_pair"]) for row in year_pair_rows],
        [float(row["f1"]) for row in year_pair_rows],
        figures_dir / "f1_by_year_pair.png",
        title="Test F1 by Year Pair",
        ylabel="F1",
        color="#59a14f",
    )
    save_bar_figure(
        side_rows,
        [str(row["side_type"]) for row in side_rows],
        [float(row["f1"]) for row in side_rows],
        figures_dir / "f1_by_side_type.png",
        title="Test F1 by Label Side Type",
        ylabel="F1",
        color="#e15759",
    )
    save_bar_figure(
        size_rows,
        [str(row["change_bin"]) for row in size_rows],
        [float(row["f1"]) for row in size_rows],
        figures_dir / "f1_by_change_density.png",
        title="Test F1 by Change Density",
        ylabel="F1",
        color="#f28e2b",
    )

    write_report(
        path=run_dir / "BASELINE_REPORT.md",
        run_name=run_dir.name,
        dataset_root=dataset_root,
        checkpoint_path=checkpoint_path,
        training_rows=training_rows,
        checkpoint_epoch=int(checkpoint.get("epoch", -1)),
        checkpoint_val_metrics=checkpoint.get("metrics", {}),
        test_metrics=test_metrics,
        threshold_rows=threshold_rows,
        best_threshold_row=best_threshold_row,
        test_best_threshold_metrics=test_best_threshold_metrics,
        zone_rows=zone_rows,
        year_rows=year_pair_rows,
        side_rows=side_rows,
        size_rows=size_rows,
        best_rows=best_rows,
        worst_rows=worst_rows,
        fn_rows=fn_rows,
        fp_rows=fp_rows,
        zero_gt_count=len(zero_gt_rows),
        total_test_samples=len(test_sample_rows),
        eval_mode_label=eval_mode,
        crop_size=crop_size,
    )

    summary = {
        "run_dir": str(run_dir),
        "checkpoint_path": str(checkpoint_path),
        "dataset_root": str(dataset_root),
        "device": str(device),
        "default_threshold": args.threshold,
        "best_validation_threshold": best_threshold_row["threshold"],
        "test_metrics_default_threshold": test_metrics,
        "test_metrics_best_validation_threshold": test_best_threshold_metrics,
    }
    save_json(run_dir / "analysis" / "analysis_summary.json", summary)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
