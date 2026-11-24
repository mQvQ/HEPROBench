<div align="center">

# HEPROBench

**A benchmark for predicting multiplexed protein images from H&E**

[Benchmark website](https://heprobench.pages.dev/) · [Code overview](#code-overview) · [Quick start](#quick-start) · [Methods](#methods) · [Documentation](docs/overview.md)

</div>

HEPROBench compares methods that predict multiplexed protein images (CODEX,
IMC, mIHC) from H&E through one training, inference and evaluation interface.
The repository contains the implementation of every benchmarked method with
its training and inference code and the configuration of each experiment, the
preprocessing and quality control of both modalities, image-, cell- and
biology-level evaluation, the clinical analyses, the computational-efficiency
measurements, and the ranking. The results of the article correspond to
version 1.0.0 ([CHANGELOG](CHANGELOG.md)).

## Code overview

| Component | Code | Configurations | Guide |
| --- | --- | --- | --- |
| Method implementations (architectures, losses, training and inference) | [`methods/<name>/implementation/`](methods) | [`configs/experiments/`](configs/experiments) | [Methods](docs/methods.md) |
| Method runners and registry | [`methods/<name>/runner.py`](methods), [`methods/registry.json`](methods/registry.json) | | [CLI](docs/unified_cli.md) |
| Pathology foundation models (DPT-FM) | [`methods/miphei_vit/implementation/hepro/src/generators/`](methods/miphei_vit/implementation/hepro/src/generators), [`methods/pfm/specs.json`](methods/pfm/specs.json) | [`configs/foundation_models/`](configs/foundation_models) | [Methods](docs/methods.md#pathology-foundation-models-dpt_fm) |
| Preprocessing and quality control (multiplex and H&E, whole-slide patches, cell features) | [`heprobench/preprocess.py`](heprobench/preprocess.py), [`heprobench/wsi.py`](heprobench/wsi.py), [`heprobench/clinical_cells.py`](heprobench/clinical_cells.py) | [`configs/preprocessing/`](configs/preprocessing) | [Preprocessing](docs/preprocessing.md) |
| Image and cell evaluation | [`heprobench/evaluate.py`](heprobench/evaluate.py), [`heprobench/cell_eval.py`](heprobench/cell_eval.py) | `evaluation` block of each experiment | [Evaluation](docs/evaluation.md) |
| Biological evaluation (cell types, neighborhoods, enrichment, spatial statistics, scale) | [`heprobench/biology/`](heprobench/biology) | [`configs/crc_codex_demo/biology.json`](configs/crc_codex_demo/biology.json) | [Biological evaluation](docs/biological_evaluation.md) |
| Overview score and ranking | [`heprobench/ranking.py`](heprobench/ranking.py) | | [Evaluation](docs/evaluation.md#overview-score) |
| Clinical evaluation: deep model (AMIL/MCAT), encoders | [`heprobench/clinical_pipeline.py`](heprobench/clinical_pipeline.py), [`heprobench/clinical_models.py`](heprobench/clinical_models.py), [`heprobench/clinical_features.py`](heprobench/clinical_features.py), [`heprobench/clinical_encoders.py`](heprobench/clinical_encoders.py) | [`configs/clinical/`](configs/clinical) | [Clinical evaluation](docs/clinical_evaluation.md) |
| Clinical evaluation: comparison against H&E, interpretable Cox model, calibration, molecular consistency | [`heprobench/clinical_analysis.py`](heprobench/clinical_analysis.py), [`heprobench/clinical_molecular.py`](heprobench/clinical_molecular.py) | [`configs/demo/clinical_analysis/`](configs/demo/clinical_analysis) | [Clinical evaluation](docs/clinical_evaluation.md) |
| Computational efficiency | [`heprobench/profile.py`](heprobench/profile.py), `methods/<name>/implementation/measure_*.py` | `evaluation.efficiency` | [Evaluation](docs/evaluation.md#computational-efficiency) |
| Adding a dataset or a method | [`examples/`](examples) | | [Add a dataset](docs/add_dataset.md), [Add a method](docs/add_method.md) |

## Quick start

### 1. Install

```bash
git clone https://github.com/mQvQ/HEPROBench.git
cd HEPROBench
conda env create -f environment.yml
conda activate heprobench
```

or, with pip (install PyTorch and torchvision for your device first):

```bash
pip install -r requirements-full.txt
pip install -e .
pytest
```

HEX additionally needs MUSK (`pip install "git+https://github.com/lilab-stanford/MUSK.git"`);
preprocessing needs the packages in `requirements-preprocessing.txt` (VALIS,
DeepCell/Mesmer and StarDist are optional and only needed for registration and
segmentation).

### 2. Demos

| Demo | Command | Data |
| --- | --- | --- |
| Evaluation stack on generated predictions | `bash run_evaluation_demo.sh` | synthetic fixture `demo_data/` |
| Every method: train, infer, validate, evaluate | `bash run_all_method_demos.sh --device cpu` | synthetic fixture |
| Every method on CRC-CODEX patches | `python scripts/download_crc_codex_demo.py` then `bash run_all_method_demos.sh --config-dir configs/crc_codex_patches_demo --device cuda:0` | 12 CRC-CODEX patch pairs (hosted) |
| CRC-CODEX regions: methods, evaluation, biological evaluation, preprocessing from raw inputs | `bash run_crc_codex_demo.sh --device cuda:0` | CRC-CODEX demo bundle in `data/crc_codex_demo/` |
| Clinical analyses | `PYTHON_BIN=python bash run_clinical_demo.sh cpu` | synthetic patients |

The CRC-CODEX demo bundle contains six whole TMA regions (H&E patches,
normalized CODEX targets of 12 channels, Mesmer cell masks), the published cell
types and cellular neighborhoods of their cells, a reference cell table of all
CRC-CODEX cells, and one region as registered raw images for the preprocessing
demo. The regions were processed with the repository preprocessing
([`configs/preprocessing/crc_codex.json`](configs/preprocessing/crc_codex.json))
from CRC-CODEX of Schürch et al. (TCIA CRC_FFPE-CODEX_CellNeighs and Mendeley
Data 10.17632/mpjzbtfgfr.1, CC BY 4.0); the bundle is built by
[`scripts/prepare_crc_codex_demo.py`](scripts/prepare_crc_codex_demo.py), and
`SHA256SUMS` in the bundle lists every file. Unpack it so that the bundle
directory is `data/crc_codex_demo/`:

```bash
mkdir -p data
tar -xzf heprobench_crc_codex_demo_v2.tar.gz -C data
mv data/heprobench_crc_codex_demo_v2 data/crc_codex_demo
```

Demo settings shorten training, so demo scores are not benchmark results. See the [demo guide](docs/end_to_end_demo.md).

### 3. Run a benchmark experiment

```bash
python -m heprobench train --config configs/experiments/rosie.json --dry-run
python -m heprobench train --config configs/experiments/rosie.json --set data.root_dir=/path/to/dataset
python -m heprobench infer --config configs/experiments/rosie.json
python -m heprobench evaluate --config configs/experiments/rosie.json --pred-dir <run_dir>/predictions
```

Experiment JSONs contain example paths; set the dataset and checkpoint
locations with `--set` or a small JSON that `extends` the experiment. Gated
foundation models read `HF_TOKEN` from the environment.

## Methods

| Method | Configuration | Formulation |
| --- | --- | --- |
| Pix2Pix | `pix2pix` | paired conditional GAN |
| HistoPlexer | `histoplexer` | paired generation with Gaussian pyramid and patch-wise contrastive losses, designed for serial sections |
| CycleGAN | `cyclegan` | unpaired, cycle-consistent GAN |
| CUT | `cut` | unpaired, patch-wise contrastive translation |
| Miphei-ViT | `miphei_vit` | dense regression, H-Optimus-0 encoder with LoRA |
| GigaTIME | `gigatime_original` | multi-label segmentation (released model, probabilities as intensities) |
| GigaTIME-Reg | `gigatime_reg` | regression formulation of the GigaTIME network |
| ROSIE | `rosie` | context-aggregated regression (8 × 8-pixel blocks) |
| HEX | `hex` | context-aggregated regression with MUSK and feature distribution smoothing (14 × 14-pixel blocks) |
| DPT-FM | `dpt_fm` | 15 frozen pathology foundation models with a DPT decoder |

Implementations, objectives and training settings are described in
[docs/methods.md](docs/methods.md), including the correction of the patch-wise
contrastive loss of HistoPlexer. Upstream sources and revisions are listed in
[UPSTREAM.md](UPSTREAM.md).

## Contributing, license and citation

New methods and datasets are submitted through the repository; the maintainers
reproduce the results, validate the predictions and evaluate submitted code on
the in-house cohorts ([CONTRIBUTING.md](CONTRIBUTING.md)). HEPROBench's own
code is released under the [MIT license](LICENSE); method implementations keep
the license of their upstream source ([UPSTREAM.md](UPSTREAM.md)). Please cite
the article listed in [CITATION.cff](CITATION.cff).
