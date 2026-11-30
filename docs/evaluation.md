# Evaluation

## Image and cell level

`python -m heprobench evaluate` scores predictions in the
[prediction format](submission_format.md) against the reference images and
cells of a dataset. `--pred-dir` is the parent of `valid/` and `test/`: the
cell-level classifiers are fitted on validation cells and scored on test cells.

```bash
python -m heprobench evaluate --config <experiment.json> --pred-dir <run>/predictions
```

`--no-perceptual` skips LPIPS and DISTS, `--no-cells` the cell level,
`--valid-pred-dir` points to validation predictions stored elsewhere.

- Image level: SSIM, PSNR, RMSE, pixel Pearson correlation, LPIPS and DISTS,
  written to `test/summary.json` and the `metrics_*.csv` tables.
- Cell level: Pearson correlation of predicted and measured cell-mean
  intensities, and F1, balanced accuracy, AUROC and AUPRC of an XGBoost
  readout of marker positivity, written to `test/cell_metrics/`.

On macOS, set `OMP_NUM_THREADS=1` if `evaluate` stops with a segmentation
fault in XGBoost.

## Overview score

```bash
python -m heprobench rank --table results_long.csv --ood-table transfer.csv --output ranking.csv
```

`results_long.csv` has the columns `method,dataset,metric,value`. Each metric
is averaged over datasets and min–max normalized across methods; the overview
score is the mean of the image-level and the cell-level means. The optional
transfer table (`method,target,ssim,lpips,cell_auroc`) gives the robustness
score.

## Computational efficiency

```bash
python -m heprobench profile --config <experiment.json> --output-dir <dir> --device cuda:0
```

[`heprobench/profile.py`](../heprobench/profile.py) runs the measurement
scripts of the method and writes `efficiency.json` with the parameter count,
the FLOPs and the inference time for one 2,048 × 2,048-pixel field of view.
`evaluate --efficiency-json <dir>/efficiency.json` adds the result to the
summary.

## Demo

```bash
bash run_evaluation_demo.sh                   # generated predictions, CPU
```

The biological analyses are described in
[Biological evaluation](biological_evaluation.md), the clinical analyses in
[Clinical evaluation](clinical_evaluation.md).
