# Clinical Evaluation Pipeline

The clinical pipeline turns HEPROBench virtual-staining submissions into
patch-level protein features and evaluates their downstream utility. Configure data paths,
cohort identifiers, labels, and checkpoint locations through JSON.

The runnable demo uses deterministic synthetic feature bags and outcomes.

## Quick start

Install the full environment, then run:

```bash
PYTHON_BIN=python bash run_clinical_demo.sh cpu
```

This creates synthetic patients and exercises four complete cross-validation
runs of the deep model, followed by the analyses of the following sections:

- H&E-only AMIL survival;
- virtual-protein-only AMIL survival;
- aligned H&E + virtual-protein MCAT survival;
- aligned H&E + virtual-protein MCAT binary classification.

Each run performs patient-level splitting, training, held-out-fold inference,
and evaluation. The script then runs the paired comparison against H&E alone,
the interpretable Cox model with calibration, and the molecular analysis on
synthetic tables in the layout of the public TCGA files. Outputs are written
below `outputs/clinical_demo/`. No patient data are used.

## Deep model: one CLI, eight stages

```bash
python -m heprobench clinical \
  --config configs/clinical/tcga_survival_fusion.json \
  --stage all
```

`--stage` may be repeated when only part of the workflow is needed:

| Stage | Input | Output |
| --- | --- | --- |
| `prepare-outcomes` | A local clinical table | Canonical `patient_id`, `slide_id`, outcome manifest |
| `extract-features` | Per-slide HEPROBench HDF5 predictions | Per-marker and patch features of the virtual-marker encoder |
| `extract-he-features` | H&E patch images of the same patches | Patch features of the H&E encoder (not part of `all`) |
| `align-features` | Virtual features, H&E features, patch-ID lists | Patch-aligned H&E and virtual bags |
| `make-splits` | Canonical manifest and feature folders | Patient-disjoint fold CSVs |
| `train` | Feature bags, outcomes, split CSVs | Best checkpoint and history for each fold |
| `infer` | Fold checkpoints and `train`, `val`, or `all` bags | Slide-level risks or class probabilities |
| `evaluate` | Clinical prediction CSV | Fold, patient, survival/classification summaries |

Use `--dry-run` to inspect the resolved plan without reading patient data or
writing outputs. Every executed run stores `resolved_config.clinical.json` and
its SHA-256 under `_heprobench`. All JSON values can be changed without editing
Python:

```bash
python -m heprobench clinical \
  --config configs/clinical/tcga_survival_virtual.json \
  --device cuda:1 \
  --output-dir /local/output/rosie_survival \
  --set train.epochs=100 \
  --set train.gradient_accumulation=32
```

## Applying the same evaluation to every benchmark method

Clinical evaluation is intentionally method-agnostic. First run the normal
HEPROBench inference command for ROSIE, HEX, HistoPlexer, CUT,
Pix2Pix/CycleGAN, GigaTIME Original, GigaTIME-Reg, MIPHEI-ViT, or a DPT-FM
encoder. Then point the clinical JSON to that method's HDF5 directory and give
it a method-specific feature and result directory:

```bash
python -m heprobench clinical \
  --config configs/clinical/tcga_survival_virtual.json \
  --set clinical.prediction_method=rosie \
  --set data.prediction_h5_dir=/local/predictions/rosie/test \
  --set data.manifest_csv=/local/private/clinical_survival_mapped.csv \
  --set data.split_dir=/local/private/shared_clinical_splits \
  --set features.root=/local/features/rosie \
  --output-dir /local/results/rosie_survival \
  --stage extract-features \
  --stage make-splits \
  --stage train \
  --stage infer \
  --stage evaluate
```

Use the same manifest and split directory for all methods in a comparison.
Only `prediction_h5_dir`, `features.root`, `clinical.prediction_method`, and the
run directory should change. The H&E-only baseline does not require virtual
predictions. The fusion configuration additionally requires CONCH H&E features
and `align-features` before training.

Replace the example paths in `configs/clinical/` with your data locations.

## Input contracts

### Canonical clinical manifest

Survival requires:

```text
patient_id,slide_id,event_time,censor
```

`censor=1` means censored; `censor=0` means the event was observed. Multiple
slides may belong to one patient, but their outcomes must agree. Classification
replaces `event_time,censor` with `label`; `clinical.class_names` defines the
stable label order.

`prepare-outcomes` maps configurable source columns into this schema. It does
not anonymize a cohort, so the resulting file is still local controlled data.
If `slide_id` is unavailable, the patient ID is used and `make-splits` can match
a unique feature directory by prefix. The formal configs use
`split.unmatched_policy="error"` so an absent or ambiguous match cannot silently
change the cohort.

### Virtual-staining HDF5

The feature extractor accepts the standard `heprobench_h5_v1` structure:

```text
/data/pred           [patch, height, width, marker]
/data/channel_names  [marker]
/data/image_paths    [patch]                 preferred patch identity
/data/rows, /data/cols                       fallback patch identity
/meta slide_name attribute                    slide identity
```

For each marker, the grayscale predicted patch is replicated to RGB, resized to
224×224, ImageNet-normalized, and embedded with DINOv2 ViT-S/14. Channel order
comes from `channel_names`. The formal feature dimension is 384 and the pinned
checkpoint SHA-256 is
`b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`.
The first run uses `torch.hub` and therefore needs network access or a populated
PyTorch cache. The `summary_stats` extractor is only for fast tests.

Each slide is materialized as:

```text
features/<slide_id>/
  virtual_channels.npy    # [patch, marker, 384]
  virtual_aggregated.npy  # [patch, 384], mean over markers
  he_aligned.npy          # [patch, 512], fusion/H&E runs
  patch_ids.json
  channels.json
```

Formal H&E features are 512-dimensional CONCH patch embeddings. Patch identities
must match the virtual prediction identities; `strict_alignment=true` rejects
missing matches. This avoids combining features from different tissue tiles.

## Model settings

The formal JSON defaults and the demo settings:

| Setting | Formal value | Demo value |
| --- | ---: | ---: |
| Cross-validation folds | 5 | 2 |
| Split seed | 1 | 1 |
| Survival time bins | 4 | 4 |
| Epochs | 100 | 1 |
| Bag batch size | 1 | 1 |
| Gradient accumulation | 32 | 2 |
| Optimizer | Adam | Adam |
| Learning rate | 2e-4 | 1e-3 |
| Weight decay | 1e-5 | 1e-5 |
| Survival objective | discrete-time NLL, alpha 0 | same |
| MCAT latent/heads/layers | 256 / 8 / 2 | 16 / 2 / 1 |
| Dropout | 0.25 | 0 |

AMIL is the gated-attention single-bag baseline. `input_modality="he"` consumes
H&E features; `input_modality="virtual"` consumes marker-averaged DINOv2
features. MCAT projects aligned H&E and per-marker virtual features, aggregates
markers with a transformer, applies cross-attention and bag attention, and
fuses both representations before prediction.

Survival bin edges are quantiles of the loaded analysis manifest before fold
training. Each fold selects the checkpoint with
the lowest validation loss. `inference.split="val"` produces one out-of-fold
prediction for every slide; use this setting for reported cross-validation
metrics.

## Metrics and outputs

Survival evaluation reports both slide-level and patient-level fold-macro
Harrell C-index. When a patient has multiple slides, risks are averaged before
patient evaluation. Patient-cluster bootstrap resampling produces the C-index
confidence interval. Fold-specific median risk groups feed Kaplan-Meier curves,
the Mantel-Cox log-rank test, and a univariable standardized-risk Cox model.

Classification evaluation averages slide probabilities by patient and reports
AUC, accuracy, and macro-F1, together with fold-macro results. AUC is binary for
two classes and macro one-vs-rest for multiclass tasks.

```text
outputs/clinical/<run>/
  resolved_config.clinical.json
  checkpoints/fold_<k>_best.pt
  history/fold_<k>.csv
  training_summary.json
  clinical_predictions.csv
  inference_summary.json
  evaluation/
    summary.json
    survival_slide_per_fold.csv
    survival_patient_per_fold.csv
    patient_risk_predictions.csv
    kaplan_meier.csv
    kaplan_meier.svg
```

Classification runs instead write `classification_per_fold.csv` and
`patient_predictions.csv`.

## Implementation

The deep model follows MCAT: the virtual channels of each patch are combined
into one token by a two-layer transformer across channels (8 heads), these
tokens attend to the H&E patch features in a single-head co-attention layer
(virtual tokens as queries), each branch passes through a two-layer transformer
and gated attention pooling, and the two 256-dimensional slide representations
are concatenated for prediction. Attention layers use
`torch.nn.MultiheadAttention`.

## Encoders

| Branch | `name` | Encoder | Input | Feature |
| --- | --- | --- | --- | --- |
| H&E (`features.he_extractor`) | `conch_v1` | CONCH ViT-B/16 | official CONCH preprocessing | 512, image embedding before projection |
| | `uni2` | UNI2-h (timm) | 224 px, ImageNet normalization | 1,536 |
| | `resnet18_ssl` | ResNet18, self-supervised on histology (checkpoint `tenpercent_resnet18.ckpt`) | 224 px, ImageNet normalization | 512 |
| | `resnet18_imagenet` | ResNet18, torchvision ImageNet weights | 224 px, ImageNet normalization | 512 |
| Virtual markers (`features.extractor`) | `dinov2_vits14` | DINOv2 ViT-S/14, one channel replicated to RGB | 224 px, ImageNet normalization | 384 per channel |
| | `kronos` | KRONOS, all channels jointly | 224 px, `uint8/255`, per-marker mean/SD of the KRONOS marker metadata | 384 per channel and patch |
| | `virtues` | VIRTUES (`virtues-sp32`), protein channels | 128 px (area downsampling), per-slide z-score per channel | 512 per channel and patch |

The encoder code is in [`heprobench/clinical_encoders.py`](../heprobench/clinical_encoders.py).
CONCH, UNI2, KRONOS and VIRTUES weights are gated by their providers and are
downloaded with the user's credentials (`HF_TOKEN`). KRONOS maps CD8A, PD-L1,
PD-1 and Pan-CK to its marker names CD8, PDL1, PD1 and CYTOKERATIN. VIRTUES
identifies each channel by the ESM-2 (`esm2_t30_150M_UR50D`) embedding of its
UniProt protein; Pan-CK uses the mean of KRT8 and KRT18 and the nuclear channel
is excluded (`prepare_virtues_embeddings`). The ResNet18 encoders were used
with the interpretable model.

## Comparison against H&E alone

```bash
python -m heprobench clinical-analysis --config configs/demo/clinical_analysis/compare_deep.json
```

`compare.predictions` maps model names to the `clinical_predictions.csv` of
deep runs on the same patients and folds, and `compare.baselines` maps each
model to its H&E-only baseline. Harrell's C-index is computed on the pooled
out-of-fold risks (and as the mean over folds). The change in C-index against
the baseline is tested by a paired patient bootstrap (10,000 resamples by
default, the same draws for all models; percentile 95% CI); a change is
considered reproducible when the CI excludes zero.

## Interpretable model and calibration

```bash
python -m heprobench clinical-analysis --config configs/demo/clinical_analysis/interpretable_cox.json
```

Inputs: a clinical table (`patient`, `time`, `event` and covariates), the
folds (`splits_<k>.csv` files of `heprobench clinical`, or a `patient,fold`
table), per-method feature tables with one row per patient (for example
`cell__mean__<marker>`, the mean cell intensity of each virtual protein marker
over the sampled patches) and mean-pooled H&E patch features per patient.

- Each model is an L2-penalized Cox regression (lifelines). Within each
  training fold, features are median-imputed and standardized; H&E features
  are imputed, standardized, reduced to 32 principal components and
  standardized again. The penalty is chosen from {0.01, 0.1, 1, 10} by
  stratified 3-fold cross-validation within the training patients.
- Out-of-fold risk scores are standardized within each fold and pooled to
  compute the C-index; the mean C-index over folds is also reported.
- Contrasts (for example H&E + virtual − H&E) use a paired bootstrap of
  patients within folds (1,000 resamples) with the fitted models fixed.
- `cox.adjusted` tests the out-of-fold virtual score in an unpenalized Cox
  model adjusted for clinical covariates (categorical covariates as indicator
  variables) and for the out-of-fold H&E risk scores.
- Calibration: the calibration slope is the coefficient of an unpenalized Cox
  regression of the outcome on the pooled out-of-fold linear predictor (ideal
  1). The integrated Brier score uses inverse probability of censoring
  weighting, survival from each training fold's Breslow baseline hazard and 100
  time points from the 5th percentile of follow-up (or the first event, if
  later) to the 80th percentile; the Kaplan–Meier estimate of each training
  fold is the uninformative reference. Differences against the baseline use a
  paired patient bootstrap (2,000 resamples).

DAPI is not a marker feature. The interpretable features of the benchmark are
computed on the same sampled whole-slide patches as the deep model
([preprocessing](preprocessing.md#whole-slide-images-for-the-clinical-analyses)).

## Molecular consistency (TCGA)

```bash
python -m heprobench molecular --config configs/demo/clinical_analysis/molecular.json
```

The real analysis needs the public TCGA PanCanAtlas files (GDC):
`EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.tsv`,
`TCGA.Kallisto.fullIDs.cibersort.relative.tsv`,
`TCGA_mastercalls.abs_tables_JSedit.fixed.txt` and
`TCGA_all_leuk_estimate.masked.20170107.tsv` in `raw_dir`, and one slide-level
feature table per cohort (`patient`, `slide`, `grid__mean__<marker>`,
`n_cells_detected`, `n_patches`). Only primary-tumour samples are used and
averaged per patient; RNA is `log2(max(x, 0) + 1)`.

- **Prespecified associations**: per cohort, the Spearman correlation of each
  virtual marker with its matched mRNA (CD8A–CD8A, CD3–CD3E, CD20–MS4A1,
  CD68–CD68, CD163–CD163, PD-L1–CD274, PD-1–PDCD1, FOXP3–FOXP3,
  CD66B–CEACAM8, Pan-CK–mean of KRT8, KRT18 and KRT19), with the CIBERSORT
  fraction of the matching immune cells, and of Pan-CK with purity (positive)
  and leukocyte fraction (negative) and of CD3 and CD8 with leukocyte fraction
  (positive): 21 tests per cohort. CIs from 1,000 patient bootstrap resamples;
  Benjamini–Hochberg correction across all tests of one method. The H&E cell
  density (nuclei per patch) is reported for the same targets.
- **All genes**: the correlation of each virtual marker with every expressed
  gene (no missing value, median `log2(x+1)` above 1, non-zero variance) and
  the percentile of the matched gene among the other expressed genes. For the
  pooled analysis all variables are standardized within each cohort and the
  genes expressed in all cohorts are used.

## Inputs needed for the TCGA analyses

| Analysis | Public inputs | Produced by |
| --- | --- | --- |
| Deep model | H&E whole-slide images (GDC), TCGA-CDR outcomes | `heprobench infer` on sampled patches, `clinical` stages |
| Interpretable model | as above, plus clinical covariates | cell and grid features of the virtual predictions, H&E patch features |
| Molecular consistency | the four PanCanAtlas files above | slide-level feature tables |
