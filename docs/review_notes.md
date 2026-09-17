# Review Package Guide

HEPROBench provides method-specific training and inference implementations,
preprocessing/QC, image and cell evaluation, clinical analysis, and
computational-efficiency tools through a shared JSON-based CLI.

## Code navigation

| Component | Reference |
| --- | --- |
| Architectures, native entrypoints, and training defaults | [Method notes](methods.md) |
| Training, inference, and configuration overrides | [Unified CLI](unified_cli.md) |
| Nine-dataset preprocessing and QC | [Dataset protocols](preprocessing_datasets.md) |
| Image, cell, and efficiency evaluation | [Evaluation](evaluation.md) |
| Clinical feature processing, models, and metrics | [Clinical evaluation](clinical_evaluation.md) |
| Real CRC-CODEX and synthetic examples | [Demo guide](end_to_end_demo.md) |
| Upstream code and licenses | [Source provenance](../UPSTREAM.md) |

The method configurations distinguish GigaTIME's binary-segmentation formulation
from GigaTIME-Reg and expose HistoPlexer's Gaussian-pyramid and patch-wise
contrastive objectives.

## Run the example workflow

```bash
python scripts/download_crc_codex_reviewer_demo.py
bash run_all_method_demos.sh --config-dir configs/reviewer_demo --device cuda:0
```

Follow the [installation instructions](../README.md#quick-start), including
HEX's MUSK dependency, before running the full matrix. The script trains,
runs validation/test inference, validates HDF5 outputs, and evaluates each
method, recording a machine-readable pass/fail report.

Demo configurations use short training runs and small data subsets. The default
evaluation includes image and cell metrics; add `--perceptual` or `--profile`
for perceptual metrics or computational profiling.

The earlier YAML-based `run_demo.sh` remains available for lightweight
interface checks with tiny model adapters. Method-specific runs use JSON
configurations as shown above.
