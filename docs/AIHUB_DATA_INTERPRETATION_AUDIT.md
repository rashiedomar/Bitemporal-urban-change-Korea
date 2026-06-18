# AIHub Data Interpretation Audit

## Status

The current custom processed datasets built in this workspace from AIHub raw TIFFs
must be treated as invalid for thesis experiments.

This includes the year-paired datasets derived by matching filenames across
`2015` to `2019`.

## Why

Official AIHub dataset documentation for dataset `491` states that:

1. the source TIFF is already a **comparison pair image**
2. the comparison pair is built in **`(N year, N+1 year)`** form
3. changed-building polygons are labeled on **only one side of the image pair**

That means our previous preprocessing assumption was wrong:

> we treated each TIFF as a single-time image and then paired different years again

This double-pairing interpretation is not valid.

## Concrete Evidence

Observed from the raw extracted files in this workspace:

- source TIFF size is consistently `1508 x 754`
- one side image is documented as a `60m x 60m` area
- many annotation polygons fall only in one half of the TIFF
- the rendered `before.png` and `after.png` looked split because the raw TIFF
  itself already contains a side-by-side image pair

## Effect On Previous Work

The following artifacts should be treated as invalid for final thesis use:

- processed year-paired datasets under `datasets_cd/AIHub_urban_building_change_processed_*`
- filtered min-change derivative built from those year-paired datasets
- baseline runs trained on those derived datasets
- figure assets generated from those derived datasets

They may still be useful as debugging history, but not as valid thesis experiments.

## Correct Reset Direction

The dataset unit should be rebuilt from the official raw TIFF semantics:

1. interpret each raw TIFF as one prebuilt image pair
2. determine left/right pair meaning from the official guide
3. rasterize labels according to the official one-side labeling rule
4. build train/val/test from the original AIHub files directly
5. visually verify several samples before starting any new training

## Immediate Action Taken

- the currently running filtered baseline training was stopped
- the incorrect presentation figures were identified as invalid
- the processed dataset alias should not be trusted until the rebuild is completed
