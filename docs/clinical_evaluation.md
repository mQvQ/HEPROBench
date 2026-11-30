# Clinical evaluation

The clinical analyses use virtual protein images predicted on whole-slide H&E
images. The code is in `heprobench/clinical_*.py`; the configurations of the
TCGA analyses are in [`configs/clinical/`](../configs/clinical), those of the
demo in [`configs/demo/`](../configs/demo).

```bash
bash run_clinical_demo.sh cpu
```

The demo runs steps 2 to 4 on simulated patients and writes the results to
`outputs/clinical_demo/`. Replace the example paths in the configurations
with your data locations to run on real cohorts.

## 1. Whole-slide patches and cell features

```bash
python -m heprobench wsi-patches --config configs/preprocessing/tcga_wsi_patches.json
python -m heprobench cell-features --config configs/preprocessing/tcga_cell_features.json
python -m heprobench calibrate-gates --config configs/preprocessing/stad_gate_calibration.json
```

`wsi-patches` samples 256-pixel patches at 0.5 µm/px from each slide and
writes `patches.csv` for `heprobench infer`. `cell-features` segments nuclei
with StarDist and writes per-slide tables of cell, grid and pixel features of
the virtual images. `calibrate-gates` sets positivity thresholds of a method on
development patches.

## 2. Deep multimodal model

```bash
python -m heprobench clinical --config configs/clinical/tcga_survival_fusion.json --stage all
```

Stages: `prepare-outcomes`, `extract-features`, `extract-he-features`,
`align-features`, `make-splits`, `train`, `infer`, `evaluate`. The model is
AMIL (H&E or virtual features) or MCAT (both). Inputs are a clinical table
(`patient_id,slide_id,event_time,censor` for survival, `label` for
classification) and the HDF5 predictions of a method
(`--set data.prediction_h5_dir=...`). H&E features use CONCH and virtual
features DINOv2 ViT-S/14; gated weights read `HF_TOKEN`.

## 3. Comparison with H&E, interpretable model, calibration

```bash
python -m heprobench clinical-analysis --config configs/demo/clinical_analysis/compare_deep.json
python -m heprobench clinical-analysis --config configs/demo/clinical_analysis/interpretable_cox.json
```

`compare` tests the change in C-index against the H&E-only model by a paired
patient bootstrap. `cox` and `calibration` fit L2-penalized Cox models on the
cell features within the cross-validation folds and report C-index, adjusted
hazard ratios, calibration slope and integrated Brier score.

## 4. Molecular consistency (TCGA)

```bash
python -m heprobench molecular --config configs/demo/clinical_analysis/molecular.json
```

Correlates virtual markers with matched mRNA, CIBERSORT fractions, tumor
purity and leukocyte fraction. The real analysis reads the public TCGA
PanCanAtlas files `EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.tsv`,
`TCGA.Kallisto.fullIDs.cibersort.relative.tsv`,
`TCGA_mastercalls.abs_tables_JSedit.fixed.txt` and
`TCGA_all_leuk_estimate.masked.20170107.tsv`.
