<div align="center">

# HEPROBench

**A benchmark for H&E-to-multiplex protein prediction**

[Benchmark website](https://heprobench.pages.dev/) · [Code overview](#code-overview) · [Quick start](#quick-start) · [Methods](#methods)

</div>

HEPROBench compares H&E-to-multiplex protein prediction methods through a shared
training, inference, and evaluation interface. This repository provides
method-specific implementations, experiment configurations, preprocessing and
quality-control code, image and cell evaluation, downstream clinical analysis,
and computational-efficiency tools.

## Code overview

| Component | Code and configurations | Guide |
| --- | --- | --- |
| Method architectures, training, and inference | [`methods/`](methods), [`configs/experiments/`](configs/experiments) | [Methods and training defaults](docs/methods.md) |
| Preprocessing and quality control | [`heprobench/preprocess.py`](heprobench/preprocess.py), [`configs/preprocessing/`](configs/preprocessing) | [Dataset protocols](docs/preprocessing_datasets.md) |
| Image and cell evaluation | [`heprobench/evaluate.py`](heprobench/evaluate.py), [`heprobench/cell_eval.py`](heprobench/cell_eval.py) | [Evaluation protocol](docs/evaluation.md) |
| Clinical evaluation | [`heprobench/clinical_pipeline.py`](heprobench/clinical_pipeline.py), [`configs/clinical/`](configs/clinical) | [Inputs, models, and analysis](docs/clinical_evaluation.md) |
| Computational efficiency | [`heprobench/profile.py`](heprobench/profile.py) and method-specific measurement scripts | [Profiling commands](docs/unified_cli.md) |

The JSON-based CLI dispatches training and inference to each method's native
implementation. It records the resolved configuration and command, and writes
predictions in a shared [HDF5 format](docs/submission_format.md).

## Quick start

### 1. Install

```bash
git clone https://github.com/mQvQ/HEPROBench.git
cd HEPROBench
conda env create -f environment.yml
conda activate heprobench-review
```

For pip installation, install PyTorch/torchvision appropriate for your device
and the system `libvips` library, then run:

```bash
pip install -r requirements-full.txt
pip install -e .
```

### 2. Run a method on the real CRC-CODEX demo

The public [CRC-CODEX demo bundle](https://huggingface.co/datasets/u3011706/HEPROBench-CRC-CODEX-review-demo)
contains 12 deidentified, registered H&E/CODEX patch pairs, four target
channels, cell-ID masks, and cell annotations. The download script pins the
dataset revision and verifies file checksums.

```bash
python scripts/download_crc_codex_reviewer_demo.py

# Train ROSIE, run validation/test inference, and evaluate the predictions.
bash run_all_method_demos.sh \
  --config-dir configs/reviewer_demo \
  --method rosie \
  --device cuda:0
```

Choose an available GPU with `--device`. The demo uses short training runs
to illustrate the workflow on a small data subset.

To run all ten method configurations, install HEX's additional MUSK dependency
and omit `--method`:

```bash
pip install "git+https://github.com/lilab-stanford/MUSK.git"
bash run_all_method_demos.sh \
  --config-dir configs/reviewer_demo \
  --device cuda:0
```

Demo settings shorten training and reduce some input sizes. MIPHEI-ViT and
DPT-FM use an unpretrained H0-mini encoder, and HEX skips pretrained MUSK
weights. Benchmark experiment configurations retain their pretrained-model
settings and require the corresponding weights and data.

The default demo evaluates image and cell metrics with LPIPS/DISTS and
computational profiling disabled. See the [demo guide](docs/end_to_end_demo.md)
for optional evaluation paths, synthetic fixtures, individual commands, and
generated artifacts.

### 3. Inspect an experiment configuration

```bash
python -m heprobench train \
  --config configs/experiments/rosie.json \
  --dry-run
```

This prints the resolved native command. Experiment JSONs contain example
paths: supply the dataset, channel information, and checkpoint locations for
your experiment before launching training or inference. Pretrained foundation
models may require provider access or local weights.

See the [CLI reference](docs/unified_cli.md) for overrides and the shared
train, infer, validate, evaluate, and profile commands.

## Methods

| Method | Configuration name | Formulation |
| --- | --- | --- |
| ROSIE | `rosie` | Context-aggregated regression |
| HEX | `hex` | Context-aggregated regression with MUSK features and FDS |
| HistoPlexer | `histoplexer` | Consecutive-section prediction with Gaussian-pyramid and patch-wise contrastive objectives |
| CUT | `cut` | Contrastive unpaired translation |
| Pix2Pix | `pix2pix` | Paired conditional GAN |
| CycleGAN | `cyclegan` | Unpaired cycle-consistent GAN |
| GigaTIME | `gigatime_original` | Multi-label binary segmentation with probabilities used as virtual stains |
| GigaTIME-Reg | `gigatime_reg` | Dense regression adaptation |
| MIPHEI-ViT | `miphei_vit` | Dense regression with a foundation-model encoder |
| DPT-FM | `dpt_fm` | Frozen pathology encoder with a DPT decoder |

HistoPlexer addresses local misalignment between consecutive tissue sections;
this setting is relevant when interpreting its performance against aligned
image-translation methods. The two GigaTIME configurations distinguish the
binary-segmentation formulation from the regression adaptation. Their native
entrypoints and training objectives are described in the [method notes](docs/methods.md).

DPT-FM configurations cover 15 pathology encoders, listed in the
[encoder registry](methods/pfm/specs.json) and
[foundation-model configurations](configs/foundation_models). The registry
records model sources and weight-loading settings.

## Additional workflows

| Task | Entry point | Details |
| --- | --- | --- |
| Preprocessing/QC | `python -m heprobench preprocess --config configs/preprocessing/crc_codex.json --dry-run` | [CRC-CODEX reference](docs/preprocessing_crc_codex.md); registration includes manual QC |
| Evaluation demo | `bash run_evaluation_demo.sh` | [Image, cell, and efficiency evaluation](docs/evaluation.md); uses generated predictions |
| Clinical demo | `PYTHON_BIN=python bash run_clinical_demo.sh cpu` | [Clinical pipeline](docs/clinical_evaluation.md); uses synthetic feature bags and outcomes |

The clinical pipeline includes virtual-protein feature extraction, feature
alignment, patient-level splitting, AMIL/MCAT training and inference, and
survival/classification metrics. H&E and fusion analyses currently take
precomputed CONCH H&E features as input.

The earlier `run_demo.sh` and YAML method configurations are retained as
lightweight interface tests using tiny model adapters. Use the JSON workflows
above to inspect the method-specific implementations.

## Documentation and source provenance

[Data format](docs/data_format.md) · [Submission format](docs/submission_format.md) ·
[CLI reference](docs/unified_cli.md) · [Demo guide](docs/end_to_end_demo.md) ·
[Source and license provenance](UPSTREAM.md)

Third-party implementations retain their upstream license terms; see
[UPSTREAM.md](UPSTREAM.md) for component sources and licensing details.
