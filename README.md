<div align="center">

# HEPROBench

**A benchmark for predicting multiplexed protein images from H&E**

[Website and leaderboard](https://heprobench.pages.dev/)

</div>

HEPROBench trains and evaluates virtual staining methods, which predict
multiplexed protein images (CODEX, IMC, mIHC) from H&E, under one protocol.
This repository contains the code of the eight benchmarked methods (Pix2Pix,
HistoPlexer, CycleGAN, CUT, Miphei-ViT, GigaTIME-Reg, ROSIE and HEX), of the
released GigaTIME model and of DPT-FM (15 frozen pathology foundation models
with a DPT decoder), the preprocessing, the image, cell-level, biological and
clinical evaluation, and efficiency profiling. The results of the article
correspond to version 1.0.0.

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

Both install PyTorch 2.6.0, whose PyPI wheels are built for CUDA 12.4 on Linux.
For another CUDA version, first install `torch==2.6.0` and
`torchvision==0.21.0` from the [PyTorch index](https://pytorch.org/get-started/previous-versions/).
HEX also needs `pip install "git+https://github.com/lilab-stanford/MUSK.git"`.
Foundation models with restricted access read a Hugging Face token from
`HF_TOKEN`; the demos do not need one.

Check the installation with `python -m pytest -q` (no data or GPU needed).

## Run

The demo downloads six regions of a public colorectal cancer CODEX dataset to
`data/crc_codex_demo/`, trains and evaluates the selected methods (default:
Pix2Pix and Miphei-ViT), and writes the results to `outputs/crc_codex_demo/`:

```bash
bash run_crc_codex_demo.sh --device cuda:0
bash run_crc_codex_demo.sh --device cuda:0 --method rosie --method cut
```

Method names: `pix2pix`, `histoplexer`, `cyclegan`, `cut`, `miphei_vit`,
`gigatime_original`, `gigatime_reg`, `rosie`, `hex`, `dpt_fm`. The demo trains
only briefly, so its scores are far below those of the benchmark. Run times,
GPU memory and disk space are listed in [docs/end_to_end_demo.md](docs/end_to_end_demo.md).

Without a GPU:

```bash
bash run_all_method_demos.sh --device cpu    # every method, one step, synthetic data
bash run_clinical_demo.sh cpu                # clinical analyses, simulated patients
```

To evaluate predictions of any model, save them in the
[prediction format](docs/submission_format.md) and run

```bash
python -m heprobench validate-submission --config <experiment.json> --pred-dir <predictions>/test --split test
python -m heprobench evaluate --config <experiment.json> --pred-dir <predictions>
```

## Documentation

| Component | Guide |
| --- | --- |
| Demos, run times and disk space | [docs/end_to_end_demo.md](docs/end_to_end_demo.md) |
| Preprocessing and quality control | [docs/preprocessing.md](docs/preprocessing.md) |
| Training and inference of each method | [docs/methods.md](docs/methods.md) |
| Image and cell-level evaluation, ranking, efficiency | [docs/evaluation.md](docs/evaluation.md) |
| Biological evaluation | [docs/biological_evaluation.md](docs/biological_evaluation.md) |
| Clinical analyses | [docs/clinical_evaluation.md](docs/clinical_evaluation.md) |
| Prediction format | [docs/submission_format.md](docs/submission_format.md) |
| Adding a dataset or a method | [docs/add_dataset.md](docs/add_dataset.md), [docs/add_method.md](docs/add_method.md) |
| Command-line reference | [docs/unified_cli.md](docs/unified_cli.md) |
| Submitting to the leaderboard | [CONTRIBUTING.md](CONTRIBUTING.md) |

## Citation and license

Please cite the article listed in [CITATION.cff](CITATION.cff).

HEPROBench's own code is released under the [MIT license](LICENSE). The method
implementations keep the licenses of their original repositories
([UPSTREAM.md](UPSTREAM.md)). The demo data are derived from Schürch et al.,
*Cell* 2020 (CC BY 4.0).
