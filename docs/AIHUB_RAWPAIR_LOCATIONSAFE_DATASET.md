# AIHub Raw-Pair Location-Safe Dataset

## Status

This document describes the corrected and location-safe raw-pair dataset build
used for the Korean benchmark derived from AIHub dataset `491`.

Dataset root:

`datasets_cd/AIHub_urban_building_change_processed_rawpair_locationsafe_v1`

## Why This Rebuild Was Needed

The earlier custom multiyear datasets in this workspace were built from a wrong assumption.

The official AIHub dataset structure already provides each raw TIFF as a paired image in
`(N year, N+1 year)` form. The corrected pipeline therefore treats each raw TIFF as one
before/after sample and rasterizes the JSON polygons directly from that pair image.

See:

- `AIHUB_DATA_INTERPRETATION_AUDIT.md`

## Raw Source

Raw root:

`datasets_cd/AIHub_urban_building_change/139.항공영상_도시건물_변화탐지_데이터/01.데이터`

Observed raw counts:

- samples: `45,701`
- official raw folders:
  - `1.Training`: `40,623`
  - `2.Validation`: `5,078`
- unique location keys: `33,207`
- year starts observed from filenames: `2015` to `2019`
- paired image size: `1508 x 754`
- per-side tile size: `754 x 754`

## Processed Structure

The corrected processed dataset stores:

- `pair/`: symlinks to the raw paired TIFFs
- `label/`: rasterized binary change masks in `754 x 754`
- `splits/`: `train.txt`, `val.txt`, `test.txt`
- `manifest.csv`: per-sample metadata and statistics
- `summary.json`: aggregate counts

## Split Policy

The final split is **location-safe** across the full dataset.

Reason:

- the official AIHub `1.Training` and `2.Validation` folders share `2,233` location keys
- using the official split as-is would leak locations between training and held-out evaluation

So the processed split was rebuilt across all `45,701` samples by grouping on
`location_key` and assigning whole locations to `train`, `val`, or `test`.

Leakage check:

- `train ∩ val`: `0`
- `train ∩ test`: `0`
- `val ∩ test`: `0`

Final split counts:

- train: `36,546` samples, `26,565` locations
- val: `4,594` samples, `3,321` locations
- test: `4,561` samples, `3,321` locations

## Change-Pixel Statistics

Overall:

- changed pixels: `1,998,929,596`
- total pixels: `25,980,775,124`
- changed-pixel ratio: `7.6939%`

By split:

- train: `7.6740%`
- val: `7.7716%`
- test: `7.7751%`

## Verification Samples

Verification figure folder:

`figures/`

Each sample is saved as:

- `before`
- `after`
- `after + overlay`
- combined panel

Selection list:

verification selection CSV stored alongside the generated figure assets

## Scripts

- rebuild script: `../scripts/prepare_aihub_rawpair_dataset.py`
- Open-CD export: `../scripts/export_aihub_subset_to_opencd.py`
- baseline trainer with raw-pair support: `../scripts/train_siamese_baseline.py`
