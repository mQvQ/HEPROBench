# Preprocessing

This page describes how paired H&E and multiplexed protein images become the
training-ready format (H&E patches, normalized target patches, cell masks,
split CSVs and cell labels), and how the whole-slide inputs and interpretable
cell features of the clinical analyses are produced.

| Part | Command | Code | Settings |
| --- | --- | --- | --- |
| Multiplex datasets | `python -m heprobench preprocess` | [`heprobench/preprocessing/`](../heprobench/preprocessing) | [`configs/preprocessing/<dataset>.json`](../configs/preprocessing), [dataset settings](preprocessing_datasets.md) |
| Whole-slide patches | `python -m heprobench wsi-patches` | [`heprobench/wsi.py`](../heprobench/wsi.py) | [`tcga_wsi_patches.json`](../configs/preprocessing/tcga_wsi_patches.json) |
| Interpretable cell features | `python -m heprobench cell-features` | [`heprobench/clinical_cells.py`](../heprobench/clinical_cells.py) | [`tcga_cell_features.json`](../configs/preprocessing/tcga_cell_features.json) |
| Positivity gates | `python -m heprobench calibrate-gates` | [`heprobench/clinical_cells.py`](../heprobench/clinical_cells.py) | [`stad_gate_calibration.json`](../configs/preprocessing/stad_gate_calibration.json) |

Every command accepts `--set KEY=VALUE` (dotted JSON keys) and `--dry-run`.

```bash
pip install -r requirements-preprocessing.txt
python -m heprobench preprocess --config configs/preprocessing/crc_codex.json --dry-run
```

VALIS needs native WSI/JVM libraries, and DeepCell/Mesmer needs TensorFlow; a
separate environment may be needed for each. OpenSlide and StarDist are needed
only by the whole-slide commands.

## Multiplex datasets

### Input manifest

`dataset.root_dir/manifests/slides.csv` lists one image pair per row (templates
in [`configs/preprocessing/templates/`](../configs/preprocessing/templates)):

| Column | Meaning |
| --- | --- |
| `sample_id`, `slide_id`, `fov_id` | sample, slide and FOV identifiers (filesystem-safe); the column names are set in `dataset.columns` |
| `group_id` | grouping key of the split (`split.group_column`) |
| `he_path`, `target_path` | H&E and multiplex image, relative to `dataset.root_dir` |
| `split` | `train`, `valid` or `test`; reused when complete (`split.reuse_existing`) |
| `region_y_px`, `region_x_px` | optional: top-left corner of a `tiling.region_size_px` region to cut from the registered pair |
| `origin_y_px`, `origin_x_px` | optional: global offset of a FOV whose tiles share a slide with other FOVs |

Without a manifest, `dataset.discover` builds it from `<root>/<sample>/<he_filename>`
and `<root>/<sample>/<target_filename>` (used by the demo below).

### Stages

`--stage` selects stages (default: all, in this order; `registration-qc` only
when enabled). Each stage writes `reports/<stage>.json` with the configuration
hash and the checksums of its inputs and outputs.

**split.** Samples are grouped by `split.group_column`; with
`split.group_pattern`, the group is the first capturing group of this regular
expression (CRC-CODEX: `(reg\d{3})`, so cores A and B of the same region number
form one group). The unique groups (`group_order`: `first_appearance` or
`sorted`) are shuffled with `np.random.seed(seed); np.random.shuffle`
(seed 42) and cut at `int(n * 0.7)` and `int(n * (0.7 + 0.1))`. An existing
complete `split` column is kept (`reuse_existing`), and `assignments_file`
assigns splits from a table (`assignments_key_column`, `split`). For CRC-CODEX
the rule reproduces the case lists in
[`templates/crc_codex_case_splits.csv`](../configs/preprocessing/templates/crc_codex_case_splits.csv)
(tested in `tests/test_preprocessing.py`). The report lists groups that fall
in more than one split.

**register.** `registration.method`: `valis` or `pre_registered`. VALIS
registers each pair with `reference_img_f` = the multiplex image
(`reference_modality: "multiplex"`) or the H&E image (`"H&E"`), passes
`align_to_reference` when it is not null, and writes every moving image with
`warp_and_save_slide(level, crop="reference", Q=quality)` (`non_rigid` is
passed when it is not null; otherwise the VALIS default applies). The
reference image is used unchanged. `registration.he_resample` resamples the H&E
image before registration with `cv2.INTER_AREA` from `source_mpp` to
`target_mpp` (or per-sample `source_mpp_column`, `target_mpp_column`; shape by
`round` or `floor_divide`; optional JPEG round trip `jpeg_quality`).
`dataset.columns.extra_target_paths` registers further multiplex images to the
same reference; their channels are appended to those of `target_path`.

**registration-qc** (optional, `registration_qc.enabled`, default false). Writes
an overlay of the inverted red channel and a raw nuclear channel
(`raw_nuclear_channel_index`) per FOV and a table
`registration_qc/registration_qc.csv`; when enabled, tiling uses only FOVs
whose `decision` is set to `accepted`. The benchmark settings do not include
this step.

**tile.** One FOV is the whole registered pair, a listed region, or a cell of a
`fov_size_px` grid. `tiling.retained_channel_indices` selects and orders the raw
channels (channel names in `<dataset>_channels.json` or `dataset.channel_names`).
With `edge_tiles: "pad"` the FOV is padded at the bottom/right to a multiple of
256 (multiplex with 0, H&E with 255) and every tile is kept; `"drop"` keeps
complete tiles only. Raw tiles are stored as `.npy` in the input dtype. H&E
tiles are written by `tiling.he_encoding`:

| `library` | Writer | `quality` |
| --- | --- | --- |
| `pyvips` | `pyvips.Image.write_to_file(*.jpg)` | null = libvips default (Q 75) |
| `pil` | `PIL.Image.save(*.jpg, quality=q)` | null = 75 |
| `cv2` | `cv2.imwrite(*.jpg)` | null = OpenCV default (95) |
| `tifffile` | uncompressed TIFF (`extension`, default `.tif`) | – |

`region_jpeg_quality` first encodes the whole FOV as a PIL JPEG of that
quality. `fallback_library` is used when `library` cannot be loaded and is
recorded in the report. The JPEG bytes depend on the libvips and libjpeg
versions: the H&E tiles of the CRC-CODEX demo bundle were written with libvips
8.10.6 and IJG libjpeg 9e (conda-forge `libvips=8.10.6`, `jpeg=9e`), which
reproduce them byte for byte; other versions, and Pillow at quality 75, give
decoded pixels that differ slightly (on the demo region, mean absolute
difference 0.73 grey levels).

**normalize.** Per channel, `q` is the TDigest `percentile` (99.9) of a
deterministic pixel sample of the raw training tiles (`fit_split`): per tile
`reshape(-1, C)[::max(1, n // s)][:s]` with `s = samples_per_patch` (10,000),
over all pixels including padding (no foreground mask).
`fit_patch_fraction` < 1 uses a random subset of the training tiles
(`default_rng(fit_patch_seed)`); `fit_unit: "fov"` samples the unpadded FOV
instead of each tile. `quantiles_file` (relative to `dataset.root_dir`;
optional `quantiles_key`, `quantiles_field`) supplies fixed quantiles instead.
The transform (`normalization.transform: "log1p_quantile"`; `"identity"` keeps
inputs that are already 8-bit, as in HEMIT) clips each marker at `q`, applies
`log2(1 + x / q)` and scales the result to 0–255:

```text
normalized = uint8( 255 * log2(1 + min(max(x, 0), q) / q) )
```

The values are computed with NumPy and written into an array of the input
dtype (`output_dtype: "preserve_input"`); `normalization.json` records `q` of
each channel.
TDigest estimates depend slightly on the order in which samples are added;
tiles are added in manifest order.

**patch-qc.** For every tile, with `N` the normalized nuclear channel
(`patch_qc.nuclear_channel`) and `H = 255 - red` of the decoded H&E tile:

- `nuclear_std` = population standard deviation of `N` over all 65,536 pixels;
  `std_reference` computes it instead on a raw channel (`channel` or
  `raw_channel_index`) normalized with a given `quantile`;
- `robust_nmi`: `cv2.GaussianBlur(·, (0, 0), sigmaX=1.5)` of `H` and `N` in
  their own dtypes, quantization `// 16`, restriction to pixels that are
  nonzero in either image (at least 100 pixels, otherwise 0) and
  `sklearn.metrics.normalized_mutual_info_score`;
- `nmi`: 64-bin histogram NMI of the whole tile (reported, not used).

A tile passes when `nuclear_std > 11` and `robust_nmi > 0.03`. All tiles and
scores are kept in `manifests/patch_qc.csv`; `splits/{split}.csv` list the
passing tiles. `channel_stats.json` holds the mean and population SD of each
normalized channel and of the H&E RGB values over all pixels of the passing
training tiles, the input statistics read by the methods
(`data.channel_stats_path`).

**segment.** `segmentation.method`:

- `mesmer`: the FOV mosaic of the raw tiles (`input: "raw"`, including
  padding) is min-max scaled per FOV, `(x - min) / (max - min + 1e-6)`; the
  Mesmer input is the nuclear channel and the maximum of the independently
  scaled `boundary_channels`; `Mesmer().predict(x, image_mpp=image_mpp,
  postprocess_kwargs_whole_cell={"maxima_algorithm": "peak_local_max"})`,
  where `image_mpp: null` omits the argument;
- `masks_from_directory`: tile masks `masks_dir/mask_filename` (missing tiles
  are empty);
- `fov_masks`: one FOV-level label image per sample (`dataset.columns.mask_path`);
- `auto`: `mesmer` when DeepCell is installed, otherwise `masks_from_directory`.

Labels are tiled with the patches; cell IDs are unique within a slide.

**cell-extract.** Per FOV and cell (all tiles, passing or not): the mean of the
normalized values and of the raw values (`raw__<channel>`) over the mask
pixels, the area, the centroid, the tile containing the centroid
(`patch_row`, `patch_col`) and `is_eval_cell` = that tile passed the patch QC.
Output: `cell_table.csv`.

### Cell labels

For each marker, a two-component Gaussian mixture
(`GaussianMixture(n_components=2, random_state=42)`, scikit-learn defaults) is
fitted to the cell intensities (mean normalized values):

- fit set (`gating.fit_cells: "all"`): all cells of all FOVs and splits,
  sampled per FOV. The FOV order (sorted names) is shuffled with
  `default_rng(42)`; from each FOV `min(ceil(500000 / S), 20000)` random cells
  with finite values are drawn (`S` FOVs), and the positive values of each
  marker are kept (`positive_only_fit`). Markers with fewer than
  `min_cells_to_fit` (2,000) values get a second pass; markers that still
  have fewer are not fitted. Above `max_cells_per_marker` (500,000) values a
  random subset of that size is fitted (`default_rng(42)`);
- label: posterior of the higher-mean component > 0.5, for every cell;
- marker QC: `sep = |mu_high - mu_low| / sqrt(0.5 (s_low^2 + s_high^2)) >= 1.5`
  and positive rate over all cells in [0.01, 0.99] (`gating_valid`).

Outputs: `cell_table_labeled.csv` (all cells, `<marker>_pos`,
`<marker>_score`), `cell_annotations.csv` (cells with `is_eval_cell`; read by
the cell evaluation), `gmm_params.json`, `gmm_marker_qc.csv` (counts and
positive rates over all cells and over evaluation cells).

### Outputs

```text
<output.root_dir>/
  channel_names.json  normalization.json  channel_stats.json  cell_table.csv  cell_table_labeled.csv
  cell_annotations.csv  gmm_params.json  gmm_marker_qc.csv
  manifests/  slides_with_split.csv  registered_slides.csv  patches_raw.csv
              patches_normalized.csv  patch_qc.csv  patches_with_masks.csv
  patches/    he/  target_raw/  target_norm/  masks/  [qc_aux/]
  splits/     train.csv  valid.csv  test.csv
  reports/    <stage>.json
```

The split CSVs have the columns read by training and evaluation
(`slide_name`, `row`, `col`, `split`, `image_path`, `target_path`,
`mask_path`). Set `data.root_dir` of an experiment config to the output root,
`data.csv_path` to `splits/{split}.csv` and `data.channel_names_file` to
`channel_names.json`.

### CRC-CODEX demo from raw images

The CRC-CODEX demo bundle (`data/crc_codex_demo`) contains one region with its
registered H&E (`raw/<region>/he_registered.ome.tiff`) and an 8-channel subset
of the raw CODEX hyperstack (`codex_raw_subset.tif`; HOECHST2, DRAQ5,
Na-K-ATPase, CD3, CD20, CD45, CD68, Cytokeratin), the quantiles of these
channels (`raw/reference.json`) and the patch QC values of the region
(`raw/reference_patch_qc.csv`), next to the training-ready tiles, masks and
cell table that `crc_codex.json` produced for all cores.

```bash
python -m heprobench preprocess --config configs/crc_codex_demo/preprocessing.json \
  --set dataset.root_dir=data/crc_codex_demo/raw
python scripts/verify_crc_codex_demo_preprocessing.py --bundle data/crc_codex_demo \
  --output outputs/crc_codex_demo/preprocessing
```

The demo runs split (from the case list), register (pre-registered), tile,
normalize (quantiles of the training set; `--set normalization.quantiles_file=null`
fits them, which needs a training region), patch-qc, segment (Mesmer if
DeepCell is installed, otherwise the masks in `data/crc_codex_demo/masks`;
`--set segmentation.method=masks_from_directory` forces the latter),
cell-extract and gate. The verification script prints the differences of the
normalized tiles, QC values, H&E tiles and cell means from the bundle.
With libvips 8.10.6 and libjpeg 9e as H&E writer, the produced normalized
tiles, H&E tiles and patch QC values are identical to the bundle. With other
JPEG encoders the normalized tiles and `nuclear_std` are identical and
`robust_nmi` differs by up to 0.0024 without changing any QC decision. Cell
means agree except for a few cells that extend into tiles without a mask in
the bundle (the bundle has masks of the passing tiles only). GMM labels fitted
on one region differ from the labels fitted on all cores.

## Whole-slide images for the clinical analyses

### Patches

`wsi-patches` reads a table of slides (`slide`, `path`) and writes, per slide,
`<output_dir>/<slide>/<patch_id>.jpeg` and `manifest.json` (centre,
pyramid level, read size, effective MPP and tissue fraction of every patch),
plus `slides.csv` and `patches.csv`.

- MPP: `openslide.mpp-x` and `openslide.mpp-y` from the slide header, both
  required; slides without them, or with `|mpp_x / mpp_y - 1| >= 0.005`, are
  excluded.
- Reading: the coarsest pyramid level with MPP <= `target_mpp` (0.5 µm/px),
  read size `round(256 * 0.5 / (mpp * downsample))`, origin
  `round(centre - span / 2)`, Pillow BICUBIC resize to 256 px, JPEG quality 95,
  no stain normalization. Patches whose footprint leaves the slide are skipped.
- Centres (default): a non-overlapping grid of 128 µm cells from the slide
  origin; a cell is tissue when at least 50% of it is tissue on a ~8 µm/px
  thumbnail (best pyramid level, Pillow BILINEAR); tissue pixel:
  `max(RGB) - min(RGB) > 12` and `15 < mean(RGB) < 240`. 512 cells are drawn
  without replacement with `np.random.default_rng(int(sha256(slide_id)[:16], 16))`
  (all if fewer). This is the procedure of TCGA-STAD, -ESCA and -UCEC.
- Centres from a file (`centres`: `slide, patch_id, center_x, center_y` in
  level-0 pixels): used for TCGA-COAD, whose patch centres are those of an
  earlier 512-patch sample of each slide. `min_patches_per_slide` excludes
  slides with fewer patches.

`patches.csv` lists the patches with `slide_name, row, col, split, image_path`
for inference.

### Interpretable cell features

`cell-features` reads the patches, one prediction HDF5 per method and slide
(`data/pred` [N, 256, 256, C], `data/image_paths`, `data/channel_names`) and
optional gates, and writes `<output_dir>/<method>/slide_features.csv` and the
shared geometry `<output_dir>/geometry/<slide>.h5`.

Per patch:

- nuclei: StarDist `2D_versatile_he`, default probability and NMS thresholds,
  on `normalize(rgb, 1, 99.8, axis=(0, 1))`, no tiling; patches without tissue
  are not segmented (`nuclei.source: "labels_dir"` reads label images instead);
- tissue support: the tissue-pixel rule, `binary_closing(disk(3))`,
  `remove_small_holes(64)`, restricted to the inner 224 × 224 frame;
- territory: `expand_labels(nuclei, 5 / mpp)` with the patch MPP;
- eligible cell: nucleus centroid in tissue, at least 95% of the territory in
  the inner frame, at least 50% and at least 10 pixels of it tissue, no contact
  with the patch edge;
- cell value: mean over the tissue pixels of the territory; grid value: mean
  over the tissue pixels of `round(8 / mpp)`-pixel squares of the inner frame
  with at least 80% tissue; pixel histogram over the tissue pixels.

Slide table columns: `cohort`, `slide`, `patient` (first 12 characters),
`n_patches`, `mpp_x`, `mpp_y`, `n_cells_detected` (all nuclei),
`n_cells_eligible`, `tissue_pixels`, `tissue_area_mm2`,
`{pixel,grid,cell}__{mean,std,q50,q90}__<marker>` and, with gates,
`{pixel,grid,cell}__positive_fraction__<marker>` (share of units above the
virtual cutoff of an eligible gate, empty otherwise) and
`cell__positive_density__<marker>` (positive cells per mm² of tissue). DAPI is
excluded. The H&E cell density is `n_cells_detected / n_patches`. The
interpretable Cox model reads these tables
([clinical evaluation](clinical_evaluation.md)).

### Positivity gates

`calibrate-gates` measures a method's predictions and the reference images on
development patches with the same geometry (StarDist on the H&E patch, `mpp`
0.345 for STAD-mIHC) and fits one gate per unit and marker:

- `GaussianMixture(2, random_state=20261020, n_init=3, reg_covar=1e-4)` on the
  reference values;
- reference cutoff: the first value x >= mu_low on a 20,001-point grid from
  mu_low to 255 with posterior(high) >= 0.5; reference prevalence p = share of
  reference values above it;
- virtual cutoff: the (1 − p) quantile of the method's values;
- eligible: separation >= 1.5, smaller weight >= 0.01, at least 100
  reference-positive and 100 reference-negative units, and
  |virtual prevalence − p| <= 0.05.

Development patches: `development_patches` (HDF5, one group per patch with
`he` and `gt`) or, when it does not exist, `development` = 16 evenly spaced,
filename-sorted patches per core from a split CSV (the STAD-mIHC validation
split). Pixel values are a random sample of 512 tissue pixels per patch
(`default_rng(20261020)`). No clinical data are used.

## Dataset settings

Per-dataset settings and their differences are listed in
[preprocessing_datasets.md](preprocessing_datasets.md). The CRC-CODEX data
source and a short walkthrough are in
[preprocessing_crc_codex.md](preprocessing_crc_codex.md).
