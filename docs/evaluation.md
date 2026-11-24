# Evaluation

`python -m heprobench evaluate` scores HDF5 predictions
([submission format](submission_format.md)) against the reference images and
cell tables of a dataset. The biological analyses built on the same predicted
cells are described in [Biological evaluation](biological_evaluation.md), the
ranking in [Overview score](#overview-score).

```bash
python -m heprobench evaluate \
  --config <experiment.json> \
  --pred-dir <run>/predictions        # contains valid/ and test/
```

`--no-perceptual` skips LPIPS and DISTS; `--no-cells` skips the cell level;
`--efficiency-json` attaches a result of `heprobench profile`.

## Image level

For every test patch and marker, RMSE, PSNR (data range 255), SSIM
(`skimage.metrics.structural_similarity`, local windows, data range 255),
pixel Pearson correlation, LPIPS (AlexNet) and DISTS are computed. LPIPS and
DISTS take each marker as a three-channel image scaled to [−1, 1] and are
computed on a slide-balanced sample of 3,000 test patches (seed 42; all patches
when there are fewer).

The values reported in the benchmark (`summary.json` → `benchmark`) are

- SSIM, PSNR, RMSE, LPIPS, DISTS: mean over markers within a patch, then mean
  over patches. A patch without a finite PSNR (identical images) counts as
  100 dB.
- Pixel PCC: computed per marker and patch, averaged over patches and markers
  within a slide and then over slides.

Per-patch, per-slide-and-marker and per-slide tables are written next to the
summary (`metrics_tile_channel.csv`, `metrics_slide_channel.csv`,
`metrics_slide.csv`).

## Cell level

Cell masks are integer maps (0 = background; IDs unique within a slide). The
predicted intensity of a cell is the mean over all its pixels in the patches of
the split, so a cell that crosses a patch border is counted once. Cells are
assigned to the split of the patch that contains their centroid; the cell table
(`evaluation.cell.annotations_csv`) lists the cells of each split with their
measured cell-mean intensities and binary labels.

- **Cell PCC**: Pearson correlation between predicted and measured cell-mean
  intensities per slide and marker, averaged over slides for each marker and
  then over markers. It is computed for all markers.
- **Binary metrics** (F1, balanced accuracy, AUROC, AUPRC) are computed for the
  gating-valid markers (`evaluation.cell.classification_markers`). For each
  method, dataset and marker, an XGBoost classifier (500 trees, learning rate
  0.05, depth 5, subsample and column subsample 0.8, L2 1,
  `scale_pos_weight` = negatives/positives of the training cells, seed 0) is
  trained on validation cells to predict the reference label from the
  predicted cell-mean intensities of all predicted channels
  (`evaluation.cell.feature_markers`; unscaled). F1 and balanced accuracy are
  computed on test cells at a predicted probability of 0.5; AUROC and AUPRC
  (average precision) from the probabilities. Test cells are pooled within a
  marker and the values are averaged over markers. Reference thresholds are
  not applied to predictions, because the methods predict on different scales.

Binary reference labels come from a two-component Gaussian mixture fitted to
the cell intensities of each cohort and marker: a cell is positive when the
posterior of the high-intensity component exceeds 0.5. A marker is
gating-valid when the two component means are separated by at least 1.5 pooled
standard deviations and its positive rate is between 0.01 and 0.99
([preprocessing](preprocessing.md#cell-labels)).

The per-cell test probabilities of the readout are written to
`cell_metrics/cell_xgb_predictions_test.csv`; they define predicted positivity
for the marker-defined spatial statistics.

## Overview score

```bash
python -m heprobench rank --table results_long.csv --ood-table transfer.csv --output ranking.csv
```

`results_long.csv` has one row per method, dataset and metric (`ssim`,
`rmse`, `psnr`, `pixel_pcc`, `lpips`, `dists`, `cell_pcc`, `f1`, `auroc`,
`auprc`, `balanced_accuracy`). Each metric is averaged over datasets and
min–max normalized across methods, with lower-is-better metrics (RMSE, LPIPS,
DISTS) inverted. Normalized metrics are averaged within the image level and
within the cell level, and the overview score is the mean of the two level
means; the cell-level rank uses the cell-level mean alone. The optional
transfer table gives the robustness score: SSIM, LPIPS (inverted) and Cell
AUROC min–max normalized across methods for each transfer target and averaged
over targets and metrics.

## Computational efficiency

`python -m heprobench profile --config <experiment.json> --output-dir <dir>`
runs the method's measurement scripts: parameter count, FLOPs and inference
time on one 2,048 × 2,048-pixel field of view (`evaluation.efficiency.region_size`),
batch size 1. GFLOPs are reported per field of view, i.e. per forward pass
multiplied by the number of passes needed to cover it, including all sliding
windows of ROSIE and HEX. The benchmark measured 17 output channels under a
12 GB GPU memory limit.

## Demo

```bash
bash run_evaluation_demo.sh                  # generated predictions, CPU
bash run_all_method_demos.sh --device cuda:0 # trained demo models, then evaluate
```

The demo cell table under `demo_data/` uses median-gated labels so that both
classes occur in a small synthetic fixture; the CRC-CODEX demo uses the
labels of the benchmark.

On macOS, PyTorch and XGBoost load separate OpenMP runtimes; if `evaluate`
stops with a segmentation fault in XGBoost after the perceptual metrics, set
`OMP_NUM_THREADS=1` (the demo scripts do this on macOS).

## Outputs

```text
<test-prediction-dir>/
  summary.json                 benchmark block, slide-macro and tile-weighted means
  metrics.csv, metrics_tile_channel.csv, metrics_slide_channel.csv, metrics_slide.csv
  cell_metrics/
    cell_values_valid.csv, cell_values_test.csv
    cell_pcc_per_slide_marker.csv, cell_pcc_summary.json
    cell_classification_per_marker.csv, cell_classification_per_slide_marker.csv
    cell_classification_summary.json
    cell_xgb_predictions_test.csv
```
