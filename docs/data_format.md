# Dataset Format

Training-ready datasets share one layout. The committed synthetic fixture is
`demo_data/`; the CRC-CODEX demo bundle (`data/crc_codex_demo/`) and every
benchmark dataset follow the same contract. How a new cohort is brought into
this format is described in [Adding a dataset](add_dataset.md).

```text
demo_data/
  metadata.csv
  channel_names.json
  channel_stats.json
  splits/
    train.csv
    valid.csv
    test.csv
  images/
  targets/
  masks/
  cell_annotations.csv
```

The bundle contains eight 256×256 RGB H&E tiles, eight matching 256×256×4
`uint8` targets (`DAPI`, `CD3`, `CD20`, and `PanCK`), and eight 256×256
`int32` cell-ID masks. The split CSVs contain
four training, two validation, and two test rows. `metadata.csv` retains all
eight rows for the original lightweight demo.

Each CSV contains one row per tile:

```text
slide_name,row,col,split,image_path,target_path,mask_path
```

Required columns:

- `slide_name`: slide identifier used to group patches into per-slide outputs.
- `row`, `col`: tile coordinates in the slide grid.
- `split`: dataset split (`train`, `valid`, or `test`; the retained legacy
  metadata uses `demo`).
- `image_path`: relative path to RGB H&E patch.
- `target_path`: relative path to multiplex target array.
- `mask_path`: relative path to the integer cell-segmentation mask.

Mask value `0` is background. Positive IDs are unique within a slide rather
than globally across the whole cohort, so the stable cell key is
`(slide_name, global_cell_id)`. The same ID may occur in adjacent patches when
a segmented cell crosses a patch boundary; cell expression is aggregated over
all of those pixels.

`cell_annotations.csv` contains one row per cell:

```text
slide_name,global_cell_id,split,DAPI,DAPI_pos,CD3,CD3_pos,...
```

Continuous marker columns provide ground truth for cell-level PCC. The
`<marker>_pos` columns provide binary labels for valid-to-test XGBoost
classification. Demo labels are deterministic median gates within each split
and are intended only for software verification.

In the CRC-CODEX demo bundle, continuous values are the cell means of the
normalized CODEX channels over the Mesmer whole-cell masks, and the binary
labels are the positivity labels of the preprocessing `gate` stage
(two-component Gaussian mixture per marker fitted on the cells of all
CRC-CODEX cores, posterior of the high component > 0.5;
`gating_valid_markers.json` lists the markers that pass the label quality
control). The cell table also has the centroid (`x`, `y`: row and column in
pixels of the core), the TMA (`tma`) and
the published cell type and cellular neighborhood of each matched cell
(`cell_type`, `neighborhood`), which the [biological evaluation](biological_evaluation.md)
uses. `reference_cells.csv.gz` holds the measured lineage-marker intensities
and published labels of all CRC-CODEX cells for the cell-type classifier.

`channel_stats.json` holds the training-set mean and SD of each normalized
channel and of the H&E RGB values (written by the preprocessing `patch-qc`
stage), used by methods for input normalization and loss weights.

`channel_names.json` is a JSON list such as:

```json
["DAPI", "CD3", "CD20", "PanCK"]
```

Targets are stored as NumPy arrays with shape `[H, W, C]` and `uint8` values.
