# UrbanCDNet: Building Change Detection for Korean Cities

**Paper:** [arXiv:2606.29781](https://arxiv.org/abs/2606.29781), Abdirashid Omar and Jonghyuk Park

`UrbanCDNet` is a task-specific Siamese CNN for Korean urban building change detection from bi-temporal aerial imagery.

This repository contains:

- preparation scripts and documentation for the corrected Korean `AIHub Urban Building Change` benchmark
- a Siamese U-Net baseline
- `UrbanCDNet`
- unified comparison against `STANet-PAM`, `BIT-R18`, and `ChangeFormer-MIT-B0`

## Motivation

Urban building change detection in this benchmark is dominated by three hard cases:

- very sparse changed regions
- strong photometric mismatch across years
- boundary-sensitive building footprints

`UrbanCDNet` was designed around those failure modes.

## Method Summary

Starting from a shared Siamese encoder, `UrbanCDNet` adds four task-specific components:

1. `Appearance-robust comparison`
   Raw difference is complemented with normalized difference and similarity cues to reduce sensitivity to brightness and contrast shifts.
2. `Local temporal alignment`
   Mid-level features are locally aligned before differencing to reduce pseudo-change from small spatial offsets.
3. `Context refinement and scene calibration`
   Lightweight context modeling and scene-level gating suppress scene-wide false positives.
4. `Boundary-aware supervision`
   An auxiliary boundary head encourages sharper building localization during training.

The released implementation keeps the internal experiment filename [`models/urbanlight_abnet.py`](models/urbanlight_abnet.py), while the public method name `UrbanCDNet` is exposed through [`models/urbancdnet.py`](models/urbancdnet.py) and the training alias `--model urbancdnet`.

![UrbanCDNet architecture](figures/model_arch.png)

## Benchmark Snapshot

The repository centers on the corrected Korean AIHub 5k split:

- train: `3998`
- validation: `503`
- test: `499`

Evaluation is reported with changed-class precision, recall, F1, and IoU after validation-based threshold selection.

## Main Results

On the locked Korean test split, `UrbanCDNet` achieves the best changed-class F1 and IoU among the evaluated models.

| Model | Precision | Recall | F1 | IoU |
|---|---:|---:|---:|---:|
| Baseline Siamese U-Net | 0.7172 | 0.7045 | 0.7108 | 0.5514 |
| UrbanCDNet | 0.7335 | 0.7696 | 0.7511 | 0.6014 |
| STANet-PAM | 0.5136 | 0.6795 | 0.5850 | 0.4134 |
| BIT-R18 | 0.6677 | 0.6015 | 0.6328 | 0.4629 |
| ChangeFormer-MIT-B0 | 0.7415 | 0.6824 | 0.7107 | 0.5512 |

Hard-case improvements over the Siamese baseline:

- sparse subset `<5%`: `0.4765 -> 0.6175`
- high photometric-gap subset: `0.6349 -> 0.7285`
- boundary F1 at `3 px`: `0.3445 -> 0.4447`

Curated benchmark artifacts:

- [`results/korean_benchmark/README.md`](results/korean_benchmark/README.md)
- [`main_comparison.csv`](results/korean_benchmark/main_comparison.csv)
- [`hard_case_breakdown.csv`](results/korean_benchmark/hard_case_breakdown.csv)
- [`all_model_boundary_metrics.csv`](results/korean_benchmark/all_model_boundary_metrics.csv)
- [`efficiency_table.csv`](results/korean_benchmark/efficiency_table.csv)

## Repository Layout

| Path | Purpose |
|---|---|
| [`models/siamese_unet.py`](models/siamese_unet.py) | Siamese U-Net baseline |
| [`models/urbancdnet.py`](models/urbancdnet.py) | Public UrbanCDNet aliases for the released model |
| [`models/urbanlight_abnet.py`](models/urbanlight_abnet.py) | Internal experiment module containing the UrbanCDNet variants |
| [`scripts/`](scripts/) | Dataset preparation, training, evaluation, and analysis scripts |
| [`configs/opencd/`](configs/opencd/) | Local Open-CD configs for the competitor models |
| [`results/korean_benchmark/`](results/korean_benchmark/) | Final benchmark tables and summaries |
| [`figures/`](figures/) | Architecture and qualitative figures |
| [`docs/`](docs/) | Dataset audit and preparation notes |

## Quick Start

For the custom PyTorch pipeline:

```bash
# install the PyTorch build that matches your CPU/CUDA setup
pip install torch torchvision
pip install -r requirements.txt
```

For the Open-CD competitor environment:

```bash
bash scripts/setup_opencd_env.sh
```

Common entry points:

```bash
python scripts/prepare_aihub_rawpair_dataset.py --help
python scripts/export_aihub_subset_to_opencd.py --help
python scripts/train_siamese_baseline.py --model siamese_unet --help
python scripts/train_siamese_baseline.py --model urbancdnet --help
python scripts/evaluate_and_analyze_siamese_baseline.py --help
python scripts/evaluate_and_analyze_opencd_competitor.py --help
```

## Dataset and Release Boundaries

This repository does not redistribute raw AIHub data, large checkpoints, or temporary training outputs. The public release includes:

- model definitions
- dataset preparation logic
- training and evaluation scripts
- benchmark tables
- selected figures and analysis summaries

## Citation

```bibtex
@article{omar2026urbancdnet,
  title   = {UrbanCDNet: Appearance-Robust and Boundary-Aware Bitemporal Change Detection for Korean Urban Building Monitoring},
  author  = {Omar, Abdirashid and Park, Jonghyuk},
  journal = {arXiv preprint arXiv:2606.29781},
  year    = {2026}
}
```
