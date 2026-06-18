#!/usr/bin/env python3
"""
Evaluate a finished Open-CD competitor checkpoint with the same changed-class
metrics used for the Siamese baseline and UrbanCDNet runs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmengine.runner import Runner
from mmengine.runner.checkpoint import load_checkpoint
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(REPO_ROOT))

from evaluate_and_analyze_siamese_baseline import (  # noqa: E402
    aggregate_rows,
    infer_side_type,
    load_manifest,
    metrics_from_counts,
    save_json,
    size_bin,
    write_csv,
)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def changed_probability_from_seg_logits(seg_logits: torch.Tensor) -> torch.Tensor:
    """Return changed-class probability map in [0, 1]."""
    if seg_logits.ndim != 3:
        raise ValueError(f"Expected [C,H,W] seg_logits, got {tuple(seg_logits.shape)}")
    if seg_logits.shape[0] > 1:
        return torch.softmax(seg_logits.float(), dim=0)[1]
    probs = seg_logits[0].float()
    if probs.min().item() < 0.0 or probs.max().item() > 1.0:
        probs = probs.sigmoid()
    return probs


def sample_id_from_metainfo(metainfo: dict) -> str:
    seg_map_path = metainfo.get("seg_map_path")
    if not seg_map_path:
        raise KeyError("Missing seg_map_path in data sample metainfo")
    return Path(seg_map_path).stem


def build_runner(config_path: Path, checkpoint_path: Path, device: torch.device) -> Runner:
    cfg = Config.fromfile(str(config_path))
    cfg.load_from = None
    cfg.resume = False
    cfg.log_level = "WARNING"
    if "visualization" in cfg.default_hooks:
        cfg.default_hooks["visualization"]["draw"] = False
    init_default_scope(cfg.get("default_scope", "opencd"))
    runner = Runner.from_cfg(cfg)
    load_checkpoint(runner.model, str(checkpoint_path), map_location="cpu")
    runner.model.to(device)
    runner.model.eval()
    return runner


def evaluate_thresholds(
    runner: Runner,
    loader,
    thresholds: list[float],
) -> list[dict[str, float]]:
    counts = {
        threshold: {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        for threshold in thresholds
    }
    with torch.no_grad():
        for batch in tqdm(loader, desc="threshold-sweep", leave=False):
            outputs = runner.model.test_step(batch)
            for data_sample in outputs:
                probs = changed_probability_from_seg_logits(data_sample.seg_logits.data.detach().cpu())
                gt = data_sample.gt_sem_seg.data.squeeze().detach().cpu() >= 0.5
                for threshold in thresholds:
                    pred = probs >= threshold
                    counts[threshold]["tp"] += int((pred & gt).sum().item())
                    counts[threshold]["fp"] += int((pred & ~gt).sum().item())
                    counts[threshold]["fn"] += int((~pred & gt).sum().item())
                    counts[threshold]["tn"] += int((~pred & ~gt).sum().item())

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


def evaluate_split(
    runner: Runner,
    loader,
    threshold: float,
    manifest_by_id: dict[str, dict[str, str]],
) -> tuple[dict[str, float], list[dict[str, object]]]:
    agg_tp = agg_fp = agg_fn = agg_tn = 0
    sample_rows: list[dict[str, object]] = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="eval", leave=False):
            outputs = runner.model.test_step(batch)
            for data_sample in outputs:
                probs = changed_probability_from_seg_logits(data_sample.seg_logits.data.detach().cpu())
                pred = probs >= threshold
                gt = data_sample.gt_sem_seg.data.squeeze().detach().cpu() >= 0.5

                sample_tp = int((pred & gt).sum().item())
                sample_fp = int((pred & ~gt).sum().item())
                sample_fn = int((~pred & gt).sum().item())
                sample_tn = int((~pred & ~gt).sum().item())

                pair_id = sample_id_from_metainfo(data_sample.metainfo)
                meta = manifest_by_id[pair_id]
                stats = metrics_from_counts(sample_tp, sample_fp, sample_fn, sample_tn)
                num_pixels = sample_tp + sample_fp + sample_fn + sample_tn
                gt_pixels = sample_tp + sample_fn
                pred_pixels = sample_tp + sample_fp
                row = {
                    "pair_id": pair_id,
                    "split": meta["split"],
                    "year_a": int(meta["year_a"]),
                    "year_b": int(meta["year_b"]),
                    "year_gap": int(meta["year_gap"]),
                    "zone_code": meta["zone_code"],
                    "zone_name": meta["zone_name"],
                    "location_key": meta["location_key"],
                    "annotation_count": int(meta.get("annotation_count", 0) or 0),
                    "left_polygon_count": int(meta.get("left_polygon_count", 0) or 0),
                    "right_polygon_count": int(meta.get("right_polygon_count", 0) or 0),
                    "boundary_polygon_count": int(meta.get("boundary_polygon_count", 0) or 0),
                    "side_type": infer_side_type(meta),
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

    return metrics_from_counts(agg_tp, agg_fp, agg_fn, agg_tn), sample_rows


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a finished Open-CD competitor run.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=REPO_ROOT / "datasets_cd" / "AIHub_urban_building_change_processed_baseline5k_v1",
    )
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--default-threshold", type=float, default=0.5)
    return parser


def main() -> None:
    args = build_argparser().parse_args()

    run_dir = args.run_dir.resolve()
    config_path = args.config.resolve()
    checkpoint_path = args.checkpoint.resolve()
    dataset_root = args.dataset_root.resolve()
    device = resolve_device(args.device)

    manifest_by_id = load_manifest(dataset_root)
    runner = build_runner(config_path, checkpoint_path, device)

    thresholds = [round(x, 2) for x in np.arange(0.10, 0.95, 0.05).tolist()]

    threshold_rows = evaluate_thresholds(runner, runner.val_loop.dataloader, thresholds)
    best_threshold_row = max(threshold_rows, key=lambda row: row["f1"])
    write_csv(run_dir / "analysis" / "val_threshold_sweep.csv", threshold_rows)

    test_metrics_default, test_sample_rows_default = evaluate_split(
        runner, runner.test_loop.dataloader, float(args.default_threshold), manifest_by_id
    )
    test_metrics_best, test_sample_rows_best = evaluate_split(
        runner, runner.test_loop.dataloader, float(best_threshold_row["threshold"]), manifest_by_id
    )

    for row in test_sample_rows_best:
        row["change_bin"] = size_bin(float(row["gt_ratio"]))

    write_csv(run_dir / "analysis" / "test_sample_metrics.csv", test_sample_rows_best)
    write_csv(run_dir / "analysis" / "test_sample_metrics_default_threshold.csv", test_sample_rows_default)

    zone_rows = aggregate_rows(test_sample_rows_best, ["zone_code", "zone_name"])
    year_rows = aggregate_rows(test_sample_rows_best, ["year_a", "year_b", "year_gap"])
    side_rows = aggregate_rows(test_sample_rows_best, ["side_type"])
    size_rows = aggregate_rows(test_sample_rows_best, ["change_bin"])
    year_pair_rows: list[dict[str, object]] = []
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

    zero_gt_rows = [row for row in test_sample_rows_best if int(row["gt_pixels"]) == 0]
    if test_sample_rows_best:
        write_csv(
            run_dir / "analysis" / "test_zero_gt_samples.csv",
            zero_gt_rows,
            fieldnames=list(test_sample_rows_best[0].keys()),
        )

    summary = {
        "run_dir": str(run_dir),
        "config_path": str(config_path),
        "checkpoint_path": str(checkpoint_path),
        "dataset_root": str(dataset_root),
        "device": str(device),
        "default_threshold": float(args.default_threshold),
        "best_validation_threshold": float(best_threshold_row["threshold"]),
        "test_metrics_default_threshold": test_metrics_default,
        "test_metrics_best_validation_threshold": test_metrics_best,
        "note": (
            "Changed-class metrics only. Open-CD mean-class validation summaries are not used here. "
            "STANet may expose effectively binary probabilities because its head thresholds distance internally."
        ),
    }
    save_json(run_dir / "analysis" / "analysis_summary.json", summary)
    save_json(run_dir / "analysis" / "test_metrics_best_val_threshold.json", test_metrics_best)
    save_json(run_dir / "analysis" / "test_metrics_default_threshold.json", test_metrics_default)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
