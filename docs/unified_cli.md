# Command-line reference

All commands are run as `python -m heprobench <command>`; `--help` lists the
options of each.

| Command | Purpose | Guide |
| --- | --- | --- |
| `train`, `infer` | train a method, write predictions | [Methods](methods.md) |
| `validate-data` | check a dataset in the training-ready format | [Adding a dataset](add_dataset.md) |
| `validate-submission` | check HDF5 predictions | [Prediction format](submission_format.md) |
| `evaluate` | image and cell-level metrics | [Evaluation](evaluation.md) |
| `rank` | overview score and ranks | [Evaluation](evaluation.md#overview-score) |
| `profile` | parameters, FLOPs, inference time | [Evaluation](evaluation.md#computational-efficiency) |
| `biology` | cell types, neighborhoods, enrichment, spatial statistics, scale | [Biological evaluation](biological_evaluation.md) |
| `preprocess` | registration, tiling, normalization, quality control, segmentation, cell labels | [Preprocessing](preprocessing.md) |
| `wsi-patches`, `cell-features`, `calibrate-gates` | inputs of the clinical analyses | [Clinical evaluation](clinical_evaluation.md) |
| `clinical`, `clinical-analysis`, `molecular` | clinical analyses | [Clinical evaluation](clinical_evaluation.md) |
| `list-methods`, `list-encoders` | registered methods and foundation-model encoders | [Methods](methods.md) |

## Experiment configurations

```bash
python -m heprobench train --config configs/experiments/rosie.json --device cuda:0
python -m heprobench infer --config configs/experiments/rosie.json --split test --device cuda:0
```

`method.name` in the JSON selects the method. Common options: `--device`,
`--batch-size`, `--split`, `--output-dir`, `--set KEY=VALUE` (dotted JSON key,
repeatable) and `--dry-run` (write the resolved configuration and print the
method's command without running it). `extends` in a JSON file merges one or
more base files; relative paths refer to the JSON file that contains them.

Each run writes `resolved_config.<task>.json` and `native_command.json` to
`output.run_dir`, and the predictions to
`<output.run_dir>/predictions/<name>/<split>/<slide>.h5`.
