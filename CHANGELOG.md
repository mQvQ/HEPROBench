# Changelog

All notable changes to this project are listed here. Versions follow
[Semantic Versioning](https://semver.org/). The results of the article
correspond to version 1.0.0.

## [1.0.0]

### Added
- Biological evaluation (`heprobench biology`): cell types against reference
  annotations with compartment and subtype levels and composition, cellular
  neighborhoods, neighborhood enrichment, cross-type L function and
  marker-defined niches, agreement against spatial scale.
- Overview score and robustness score (`heprobench rank`).
- Clinical analyses (`heprobench clinical-analysis`, `heprobench molecular`):
  paired patient bootstrap of the change in C-index against H&E alone,
  interpretable Cox model on cell-level virtual features with adjusted hazard
  ratios, calibration slope and integrated Brier score, molecular consistency
  with TCGA mRNA, CIBERSORT, purity and leukocyte fraction.
- H&E encoders CONCH, UNI2, ResNet18 (self-supervised and ImageNet) and
  virtual-marker encoders DINOv2, KRONOS and VIRTUES for the clinical models.
- Cell AUPRC and per-cell readout probabilities in the cell-level evaluation.
- HistoPlexer inference-weight selection on the validation set.
- Training and inference code of the benchmark runs for all methods,
  including the HEX feature distribution smoothing of the upstream
  implementation, CUT distributed training, CycleGAN checkpoint selection, the
  Miphei-ViT/GigaTIME-Reg/DPT-FM training entry point with its configurations,
  and zero-shot inference of the released GigaTIME model.
- Extended CRC-CODEX demo with whole regions, published cell types and
  neighborhoods (preparation script and checksums).
- Registration of methods from an external registry file; templates and
  guides for adding a dataset or a method.
- `LICENSE` (MIT), `CITATION.cff`, `CONTRIBUTING.md`.

### Changed
- HistoPlexer: the features of the generated image used by the patch-wise
  contrastive loss keep the autograd graph, so that the loss trains the
  generator.
- ROSIE inference aligns the sampling grid to pixel centres.
- Image metrics are reported with the aggregation of the benchmark tables
  (patch means for SSIM, PSNR, RMSE, LPIPS and DISTS; slide-macro pixel PCC).
- The cell-level XGBoost readout uses unscaled predicted intensities.
- Package name `heprobench`, environment name `heprobench`; demo
  configurations under `configs/crc_codex_demo/`.
- Installation: `environment.yml` takes only Python from conda-forge;
  `requirements-full.txt` pins PyTorch 2.6.0 / torchvision 0.21.0 and installs
  libvips with `pyvips[binary]`. Before, the pip step of `conda env create`
  replaced the CUDA build of PyTorch from the `pytorch` channel by the newest
  PyPI wheel, and pyvips could load a libvips other than the one it was built
  against.

## [0.1.0]
- First public release: method implementations, JSON CLI, preprocessing and
  quality control, image and cell evaluation, deep clinical model, profiling,
  CRC-CODEX and synthetic demos.
