<div align="center">

# HEPROBench

**A benchmark for predicting multiplexed protein images from H&E**

[Website and leaderboard](https://heprobench.pages.dev/) · [Documentation](docs/overview.md)

</div>

Virtual staining methods predict multiplexed protein images (CODEX, IMC, mIHC)
from an H&E image of the same tissue. HEPROBench trains and evaluates these
methods under one protocol. This repository contains

- the code of the eight benchmarked methods, of the released GigaTIME model
  and of DPT-FM (15 frozen pathology foundation models with a DPT decoder),
  with the training and inference settings of the benchmark;
- the preprocessing of paired H&E and multiplexed images: registration,
  intensity normalization, patch quality control and cell segmentation;
- the evaluation: image metrics, cell-level metrics, cell types and spatial
  organization, and downstream clinical analyses;
- a small demo dataset derived from a public CODEX dataset, and demos of the
  methods, the preprocessing and the evaluation.

## Installation

```bash
git clone https://github.com/mQvQ/HEPROBench.git
cd HEPROBench
conda env create -f environment.yml
conda activate heprobench
```

Without conda, in a Python 3.11 environment:

```bash
pip install -r requirements-full.txt
pip install -e .
```

Both install PyTorch 2.6.0, whose wheels on PyPI are built for CUDA 12.4 on
Linux. For another CUDA version, first install `torch==2.6.0` and
`torchvision==0.21.0` from the [PyTorch index](https://pytorch.org/get-started/previous-versions/)
for that version.

The installation takes a few minutes and about 7 GB for the environment, plus
about 5 GB of package caches. `pytest` checks it in about a minute and needs no
data or GPU; on a machine with an NVIDIA driver it also checks that PyTorch can
use the GPU.

## Quick start

The demo dataset holds six tissue regions of a public colorectal cancer CODEX
dataset (155 MB download, 340 MB unpacked). One command downloads it, trains
two methods (about 12 minutes on one RTX 3090), and evaluates them:

```bash
bash run_crc_codex_demo.sh --device cuda:0
```

The script

1. downloads the demo data to `data/crc_codex_demo/`;
2. trains Pix2Pix and Miphei-ViT and predicts the validation and test regions;
3. computes the image and cell-level metrics;
4. evaluates cell types, cellular neighborhoods and their spatial relations
   against the published annotations;
5. runs the preprocessing on one region from its registered raw images.

Results are written to `outputs/crc_codex_demo/`. Choose other methods with
`--method`, for example `--method rosie --method cut`. The demo trains only
briefly, so its scores are far below those of fully trained models.

The clinical analyses (survival models, comparison with H&E features,
association with gene expression) have their own demo on simulated patients:

```bash
bash run_clinical_demo.sh cpu
```

## Use it on your own data

1. **Prepare the data.** Bring your paired images into the
   [data format](docs/data_format.md), either directly or with the
   [preprocessing pipeline](docs/preprocessing.md) and a configuration for your
   dataset ([how to add a dataset](docs/add_dataset.md)).

2. **Evaluate predictions.** Predictions from any model can be evaluated once
   they are saved in the [prediction format](docs/submission_format.md):
   `python -m heprobench validate-submission` checks the files and
   `python -m heprobench evaluate` computes the image- and cell-level metrics
   ([command-line reference](docs/unified_cli.md)).

## Add your own method

A new method needs a small runner script and one entry in a registry file; the
framework code stays unchanged. [`examples/new_method/`](examples/new_method)
is a template, and [the guide](docs/add_method.md) explains each step. To
submit predictions to the leaderboard, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Methods

The eight benchmarked methods are Pix2Pix, HistoPlexer, CycleGAN, CUT,
Miphei-ViT, GigaTIME-Reg, ROSIE and HEX. The released GigaTIME model and DPT-FM
were evaluated in addition.

| Method | Name in configurations | Approach |
| --- | --- | --- |
| Pix2Pix | `pix2pix` | paired conditional GAN |
| HistoPlexer | `histoplexer` | paired GAN with Gaussian pyramid and patch-wise contrastive losses, designed for serial sections |
| CycleGAN | `cyclegan` | unpaired, cycle-consistent GAN |
| CUT | `cut` | unpaired, patch-wise contrastive translation |
| Miphei-ViT | `miphei_vit` | dense regression with the H-Optimus-0 encoder |
| GigaTIME | `gigatime_original` | multi-label segmentation, released model |
| GigaTIME-Reg | `gigatime_reg` | regression version of the GigaTIME network |
| ROSIE | `rosie` | regression of local mean intensities (8 × 8-pixel blocks) |
| HEX | `hex` | regression of local mean intensities with the MUSK encoder (14 × 14-pixel blocks) |
| DPT-FM | `dpt_fm` | one of 15 frozen pathology foundation models with a DPT decoder |

[docs/methods.md](docs/methods.md) describes each implementation and its
training settings, including the correction of the patch-wise contrastive loss
of HistoPlexer. HEX needs one extra package:
`pip install "git+https://github.com/lilab-stanford/MUSK.git"`. Foundation
models with restricted access read a Hugging Face token from the environment
variable `HF_TOKEN`.

## Repository layout

```text
methods/          one directory per method: implementation and runner
configs/          experiments, preprocessing of each dataset, demos, clinical analyses
heprobench/       command-line interface, preprocessing, evaluation, clinical analyses
examples/         templates for a new dataset and a new method
docs/             guides
```

| Topic | Guide |
| --- | --- |
| Preprocessing and quality control | [docs/preprocessing.md](docs/preprocessing.md) |
| Image and cell-level evaluation, ranking, efficiency | [docs/evaluation.md](docs/evaluation.md) |
| Cell types, neighborhoods and spatial analyses | [docs/biological_evaluation.md](docs/biological_evaluation.md) |
| Clinical analyses | [docs/clinical_evaluation.md](docs/clinical_evaluation.md) |
| Command-line reference | [docs/unified_cli.md](docs/unified_cli.md) |

## Citation and license

Please cite the article listed in [CITATION.cff](CITATION.cff). The code and
the leaderboard are versioned; the results of the article correspond to
version 1.0.0 of this repository.

HEPROBench's own code is released under the [MIT license](LICENSE). The method
implementations keep the licenses of their original repositories, which are
listed in [UPSTREAM.md](UPSTREAM.md). The demo data are derived from
Schürch et al., *Cell* 2020 (CC BY 4.0).
