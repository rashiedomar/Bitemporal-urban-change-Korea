#!/usr/bin/env python3
"""
Analyze baseline robustness against photometric appearance mismatch.

This script estimates pair-level appearance gap on unchanged pixels, merges the
gap scores with saved baseline test metrics, and writes a report plus figures.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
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


def split_pair_image(image: Image.Image) -> tuple[Image.Image, Image.Image]:
    width, height = image.size
    if width % 2 != 0:
        raise ValueError(f"Expected even pair width, got {width}x{height}")
    tile_width = width // 2
    return image.crop((0, 0, tile_width, height)), image.crop((tile_width, 0, width, height))


def load_manifest_by_id(dataset_root: Path) -> dict[str, dict[str, str]]:
    rows = read_csv_rows(dataset_root / "manifest.csv")
    return {row["pair_id"]: row for row in rows}


def compute_luminance(image: np.ndarray) -> np.ndarray:
    return (
        0.299 * image[..., 0].astype(np.float32)
        + 0.587 * image[..., 1].astype(np.float32)
        + 0.114 * image[..., 2].astype(np.float32)
    )


def hellinger_distance(values_a: np.ndarray, values_b: np.ndarray, bins: int = 32) -> float:
    hist_a, _ = np.histogram(values_a, bins=bins, range=(0.0, 255.0), density=False)
    hist_b, _ = np.histogram(values_b, bins=bins, range=(0.0, 255.0), density=False)
    if hist_a.sum() == 0 or hist_b.sum() == 0:
        return 0.0
    pa = hist_a.astype(np.float64) / hist_a.sum()
    pb = hist_b.astype(np.float64) / hist_b.sum()
    return float(np.sqrt(np.maximum(0.0, 1.0 - np.sum(np.sqrt(pa * pb)))))


def safe_mean(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    return float(values.mean())


def safe_std(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    return float(values.std())


def compute_sample_gap(pair_path: Path, mask_path: Path) -> dict[str, float]:
    pair = Image.open(pair_path).convert("RGB")
    image_a_pil, image_b_pil = split_pair_image(pair)
    mask_pil = Image.open(mask_path).convert("L")

    image_a = np.asarray(image_a_pil)
    image_b = np.asarray(image_b_pil)
    mask = np.asarray(mask_pil) > 0
    unchanged = ~mask
    if unchanged.sum() == 0:
        unchanged = np.ones_like(mask, dtype=bool)

    lum_a = compute_luminance(image_a)
    lum_b = compute_luminance(image_b)
    lum_a_u = lum_a[unchanged]
    lum_b_u = lum_b[unchanged]

    rgb_a_u = image_a[unchanged]
    rgb_b_u = image_b[unchanged]

    brightness_gap = abs(safe_mean(lum_a_u) - safe_mean(lum_b_u)) / 255.0
    contrast_gap = abs(safe_std(lum_a_u) - safe_std(lum_b_u)) / 255.0
    dark_fraction_gap = abs(float((lum_a_u < 64.0).mean()) - float((lum_b_u < 64.0).mean()))
    color_mean_gap = float(np.mean(np.abs(rgb_a_u.mean(axis=0) - rgb_b_u.mean(axis=0)))) / 255.0
    luminance_hist_gap = hellinger_distance(lum_a_u, lum_b_u, bins=32)

    return {
        "brightness_gap": brightness_gap,
        "contrast_gap": contrast_gap,
        "dark_fraction_gap": dark_fraction_gap,
        "color_mean_gap": color_mean_gap,
        "luminance_hist_gap": luminance_hist_gap,
        "unchanged_pixel_ratio": float(unchanged.mean()),
    }


def zscore(values: np.ndarray) -> np.ndarray:
    mean = values.mean()
    std = values.std()
    if std < 1e-8:
        return np.zeros_like(values, dtype=np.float64)
    return (values - mean) / std


def rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and values[order[j]] == values[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    if x.std() < 1e-8 or y.std() < 1e-8:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    return pearson(rankdata(x), rankdata(y))


def metrics_from_counts(tp: int, fp: int, fn: int, tn: int) -> dict[str, float]:
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2.0 * precision * recall / (precision + recall + 1e-8)
    iou = tp / (tp + fp + fn + 1e-8)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
    }


def aggregate_by_bin(rows: list[dict[str, object]], key: str) -> list[dict[str, object]]:
    groups: dict[str, dict[str, object]] = {}
    for row in rows:
        bin_name = str(row[key])
        group = groups.setdefault(
            bin_name,
            {
                key: bin_name,
                "samples": 0,
                "tp": 0,
                "fp": 0,
                "fn": 0,
                "tn": 0,
                "gt_pixels": 0,
                "pred_pixels": 0,
                "photometric_gap_score_sum": 0.0,
                "brightness_gap_sum": 0.0,
                "contrast_gap_sum": 0.0,
                "dark_fraction_gap_sum": 0.0,
                "color_mean_gap_sum": 0.0,
                "luminance_hist_gap_sum": 0.0,
            },
        )
        group["samples"] += 1
        group["tp"] += int(float(row["tp"]))
        group["fp"] += int(float(row["fp"]))
        group["fn"] += int(float(row["fn"]))
        group["tn"] += int(float(row["tn"]))
        group["gt_pixels"] += int(float(row["gt_pixels"]))
        group["pred_pixels"] += int(float(row["pred_pixels"]))
        group["photometric_gap_score_sum"] += float(row["photometric_gap_score"])
        group["brightness_gap_sum"] += float(row["brightness_gap"])
        group["contrast_gap_sum"] += float(row["contrast_gap"])
        group["dark_fraction_gap_sum"] += float(row["dark_fraction_gap"])
        group["color_mean_gap_sum"] += float(row["color_mean_gap"])
        group["luminance_hist_gap_sum"] += float(row["luminance_hist_gap"])

    out: list[dict[str, object]] = []
    for name, group in groups.items():
        metrics = metrics_from_counts(group["tp"], group["fp"], group["fn"], group["tn"])
        samples = max(1, int(group["samples"]))
        total_pixels = group["tp"] + group["fp"] + group["fn"] + group["tn"]
        out.append(
            {
                key: name,
                "samples": group["samples"],
                **metrics,
                "gt_ratio": group["gt_pixels"] / (total_pixels + 1e-8),
                "pred_ratio": group["pred_pixels"] / (total_pixels + 1e-8),
                "photometric_gap_score": group["photometric_gap_score_sum"] / samples,
                "brightness_gap": group["brightness_gap_sum"] / samples,
                "contrast_gap": group["contrast_gap_sum"] / samples,
                "dark_fraction_gap": group["dark_fraction_gap_sum"] / samples,
                "color_mean_gap": group["color_mean_gap_sum"] / samples,
                "luminance_hist_gap": group["luminance_hist_gap_sum"] / samples,
            }
        )
    order = {"low": 0, "medium": 1, "high": 2}
    out.sort(key=lambda row: order[str(row[key])])
    return out


def save_gap_scatter(rows: list[dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray([float(row["photometric_gap_score"]) for row in rows], dtype=np.float64)
    y = np.asarray([float(row["f1"]) for row in rows], dtype=np.float64)
    coeffs = np.polyfit(x, y, deg=1)
    xx = np.linspace(x.min(), x.max(), 100)
    yy = coeffs[0] * xx + coeffs[1]

    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    ax.scatter(x, y, s=18, alpha=0.6, color="#4e79a7", edgecolors="none")
    ax.plot(xx, yy, color="#d62728", linewidth=2)
    ax.set_title("Photometric Gap vs Test F1")
    ax.set_xlabel("Photometric gap score")
    ax.set_ylabel("Per-sample F1")
    ax.grid(True, alpha=0.25)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_gap_bin_metrics(bin_rows: list[dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [str(row["gap_bin"]).title() for row in bin_rows]
    precision = [float(row["precision"]) for row in bin_rows]
    recall = [float(row["recall"]) for row in bin_rows]
    f1 = [float(row["f1"]) for row in bin_rows]

    x = np.arange(len(labels))
    width = 0.24
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    ax.bar(x - width, precision, width=width, label="Precision")
    ax.bar(x, recall, width=width, label="Recall")
    ax.bar(x + width, f1, width=width, label="F1")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Baseline Metrics by Photometric Gap Bin")
    ax.set_ylabel("Score")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="lower left")
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def markdown_table(rows: list[dict[str, object]], columns: list[tuple[str, str]]) -> str:
    header = "| " + " | ".join(label for _k, label in columns) + " |"
    divider = "| " + " | ".join("---" for _ in columns) + " |"
    lines = [header, divider]
    for row in rows:
        vals = []
        for key, _label in columns:
            value = row[key]
            if isinstance(value, float):
                vals.append(f"{value:.4f}")
            else:
                vals.append(str(value))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def write_report(
    output_path: Path,
    run_dir: Path,
    dataset_root: Path,
    low_high_delta: dict[str, float],
    correlations: dict[str, float],
    bin_rows: list[dict[str, object]],
    low_change_bin_rows: list[dict[str, object]],
    top_high_gap_rows: list[dict[str, object]],
) -> None:
    report = f"""# Photometric Gap Robustness Analysis

## Setup

- Baseline run: `{run_dir.name}`
- Dataset root: `{dataset_root}`
- Gap estimation uses only unchanged pixels (`mask == 0`) so the score reflects appearance mismatch more than real structural change.
- Composite photometric gap score is the mean z-score of:
  - brightness gap
  - contrast gap
  - dark-pixel fraction gap
  - RGB mean gap
  - luminance histogram Hellinger distance

## Performance by Photometric Gap Bin

{markdown_table(bin_rows, [('gap_bin', 'Gap Bin'), ('samples', 'Samples'), ('photometric_gap_score', 'Gap Score'), ('precision', 'Precision'), ('recall', 'Recall'), ('f1', 'F1'), ('iou', 'IoU'), ('gt_ratio', 'GT Ratio'), ('pred_ratio', 'Pred Ratio')])}

## Controlled View: Sparse-Change Samples (`GT ratio < 5%`)

{markdown_table(low_change_bin_rows, [('gap_bin', 'Gap Bin'), ('samples', 'Samples'), ('photometric_gap_score', 'Gap Score'), ('precision', 'Precision'), ('recall', 'Recall'), ('f1', 'F1'), ('iou', 'IoU'), ('gt_ratio', 'GT Ratio'), ('pred_ratio', 'Pred Ratio')])}

## Low vs High Gap

- F1 drop from low-gap to high-gap: `{low_high_delta['f1_drop']:.4f}`
- Precision drop from low-gap to high-gap: `{low_high_delta['precision_drop']:.4f}`
- Recall drop from low-gap to high-gap: `{low_high_delta['recall_drop']:.4f}`
- For sparse-change samples (`GT ratio < 5%`), the high-gap penalty is more meaningful because those pairs are more vulnerable to pseudo-change hallucination.

## Correlation with Sample Metrics

- Pearson(gap, F1): `{correlations['pearson_f1']:.4f}`
- Spearman(gap, F1): `{correlations['spearman_f1']:.4f}`
- Pearson(gap, precision): `{correlations['pearson_precision']:.4f}`
- Spearman(gap, precision): `{correlations['spearman_precision']:.4f}`
- Pearson(gap, recall): `{correlations['pearson_recall']:.4f}`
- Spearman(gap, recall): `{correlations['spearman_recall']:.4f}`

## Interpretation

1. If high-gap samples show worse precision or F1, then the baseline is confusing appearance mismatch with real change.
2. If recall stays relatively high while precision falls, the model is over-predicting pseudo-change under illumination or tone mismatch.
3. This directly motivates a thesis model with an appearance-robust comparison block before decoding.

## Highest Gap Samples

{markdown_table(top_high_gap_rows, [('pair_id', 'Pair ID'), ('gap_bin', 'Gap Bin'), ('photometric_gap_score', 'Gap Score'), ('brightness_gap', 'Brightness'), ('contrast_gap', 'Contrast'), ('dark_fraction_gap', 'Dark Frac'), ('color_mean_gap', 'Color Mean'), ('luminance_hist_gap', 'Hist Dist'), ('f1', 'F1'), ('precision', 'Precision'), ('recall', 'Recall')])}

## Figures

- `analysis/figures/photometric_gap_vs_f1.png`
- `analysis/figures/metrics_by_photometric_gap.png`
"""
    output_path.write_text(report, encoding="utf-8")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze baseline robustness against photometric appearance mismatch.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    run_dir = args.run_dir.resolve()
    dataset_root = args.dataset_root.resolve()

    manifest_by_id = load_manifest_by_id(dataset_root)
    sample_rows = read_csv_rows(run_dir / "analysis" / "test_sample_metrics.csv")

    merged_rows: list[dict[str, object]] = []
    for row in sample_rows:
        pair_id = row["pair_id"]
        manifest_row = manifest_by_id[pair_id]
        gap = compute_sample_gap(
            dataset_root / manifest_row["pair_path"],
            dataset_root / manifest_row["mask_path"],
        )
        merged = {
            **row,
            **gap,
        }
        merged_rows.append(merged)

    metric_names = [
        "brightness_gap",
        "contrast_gap",
        "dark_fraction_gap",
        "color_mean_gap",
        "luminance_hist_gap",
    ]
    zscores = []
    for name in metric_names:
        values = np.asarray([float(row[name]) for row in merged_rows], dtype=np.float64)
        zscores.append(zscore(values))
    composite = np.mean(np.stack(zscores, axis=1), axis=1)
    q1, q2 = np.quantile(composite, [1.0 / 3.0, 2.0 / 3.0])

    for idx, row in enumerate(merged_rows):
        row["photometric_gap_score"] = float(composite[idx])
        if composite[idx] <= q1:
            row["gap_bin"] = "low"
        elif composite[idx] <= q2:
            row["gap_bin"] = "medium"
        else:
            row["gap_bin"] = "high"

    write_csv(run_dir / "analysis" / "photometric_gap_per_sample.csv", merged_rows)

    bin_rows = aggregate_by_bin(merged_rows, "gap_bin")
    write_csv(run_dir / "analysis" / "photometric_gap_bin_metrics.csv", bin_rows)
    low_change_rows = [row for row in merged_rows if float(row["gt_ratio"]) < 0.05]
    low_change_bin_rows = aggregate_by_bin(low_change_rows, "gap_bin")
    write_csv(run_dir / "analysis" / "photometric_gap_lowchange005_bin_metrics.csv", low_change_bin_rows)

    x = np.asarray([float(row["photometric_gap_score"]) for row in merged_rows], dtype=np.float64)
    f1 = np.asarray([float(row["f1"]) for row in merged_rows], dtype=np.float64)
    precision = np.asarray([float(row["precision"]) for row in merged_rows], dtype=np.float64)
    recall = np.asarray([float(row["recall"]) for row in merged_rows], dtype=np.float64)
    correlations = {
        "pearson_f1": pearson(x, f1),
        "spearman_f1": spearman(x, f1),
        "pearson_precision": pearson(x, precision),
        "spearman_precision": spearman(x, precision),
        "pearson_recall": pearson(x, recall),
        "spearman_recall": spearman(x, recall),
    }

    low_row = next(row for row in bin_rows if str(row["gap_bin"]) == "low")
    high_row = next(row for row in bin_rows if str(row["gap_bin"]) == "high")
    deltas = {
        "f1_drop": float(low_row["f1"]) - float(high_row["f1"]),
        "precision_drop": float(low_row["precision"]) - float(high_row["precision"]),
        "recall_drop": float(low_row["recall"]) - float(high_row["recall"]),
    }

    figures_dir = run_dir / "analysis" / "figures"
    save_gap_scatter(merged_rows, figures_dir / "photometric_gap_vs_f1.png")
    save_gap_bin_metrics(bin_rows, figures_dir / "metrics_by_photometric_gap.png")

    top_high_gap_rows = sorted(
        [row for row in merged_rows if str(row["gap_bin"]) == "high"],
        key=lambda row: float(row["photometric_gap_score"]),
        reverse=True,
    )[:10]
    write_report(
        run_dir / "analysis" / "PHOTOMETRIC_GAP_REPORT.md",
        run_dir,
        dataset_root,
        deltas,
        correlations,
        bin_rows,
        low_change_bin_rows,
        top_high_gap_rows,
    )

    summary = {
        "run_dir": str(run_dir),
        "dataset_root": str(dataset_root),
        "quantiles": {"q1": float(q1), "q2": float(q2)},
        "bin_metrics": bin_rows,
        "low_change_bin_metrics_gt_lt_005": low_change_bin_rows,
        "deltas": deltas,
        "correlations": correlations,
    }
    save_json(run_dir / "analysis" / "photometric_gap_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
