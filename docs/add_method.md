# Adding a method

A method is added without changing the framework code: it brings its own
implementation and runner and is registered in a registry file. A complete,
runnable template is [`examples/new_method/`](../examples/new_method)
(a per-channel linear regression from H&E RGB values); the test
[`tests/test_extending.py`](../tests/test_extending.py) registers it together
with a toy dataset and runs train → infer → validate → evaluate.

Two scripts automate the steps below:

```bash
python scripts/scaffold_method.py my_method                # runner, registry entry, configuration
python scripts/check_method.py --config configs/crc_codex_demo/my_method.json --device cuda:0
```

`scaffold_method.py` copies the template runner to `methods/my_method/`,
writes `methods/my_method/registry.json` and an experiment configuration for a
dataset in the [data format](data_format.md) (default: the CRC-CODEX demo
bundle in `data/crc_codex_demo/`, written to `configs/crc_codex_demo/my_method.json`).
The new method runs at once with the template's linear regression, which is
then replaced by the method's own code. `check_method.py` runs dry runs of
`train` and `infer`, `validate-data` on every split, `train`, `infer` on the
validation and test splits, `validate-submission` of both and `evaluate`, and
writes `<run_dir>/check_method.json` with the status of each step and the
logs in `<run_dir>/check_logs/`.

## 1. Implementation and runner

Place the method's code under `methods/<name>/implementation/` (for a method
contributed to the benchmark) or anywhere for local use. The runner is the only
interface to HEPROBench. It is called as

```text
python runner.py train --config <run_dir>/resolved_config.train.json
python runner.py infer --config <run_dir>/resolved_config.infer.json
```

`--dry-run` is appended for `heprobench ... --dry-run`; the runner should then
print the native command it would run and exit. The resolved configuration is
the user's experiment JSON after `extends`, CLI overrides and `--set` values;
relative paths in it, including those inherited through `extends`, refer to
the user's file, whose path is stored in `_heprobench.source_config`. The
command-line options arrive as configuration values: `--device` as
`runtime.device`, `--split` as `inference.split` (for `infer`), `--batch-size`
as `train.batch_size` or `inference.batch_size`, `--output-dir` as
`output.run_dir`. Environment variables `HEPROBENCH_METHOD`,
`HEPROBENCH_TASK` and `HEPROBENCH_RUN_DIR` are set, and `PYTHONPATH` starts
with the directory of the `heprobench` package that dispatched the task, so the
runner can import it without an installation. The runners of the
benchmarked methods (`methods/<name>/runner.py`) show how a native command line
is built from the JSON (`methods/runner_utils.py`).

The runner reads the patches listed in the split CSVs of the dataset
([data format](data_format.md); `heprobench.config.load_dataset_config` and
`heprobench.schema.load_records` return them as records): RGB H&E images and
target arrays of shape `[H, W, C]` with `uint8` values, the normalized
intensities (`255 · log2(1 + min(x, q) / q)`, [preprocessing](preprocessing.md)),
channels in the order of `channel_names.json`. Training may use the training
and validation splits; the test split is used only by `infer`.

`infer` must write one HDF5 file per slide and split in the
[submission format](submission_format.md), e.g.
`<run_dir>/predictions/{valid,test}/<slide>.h5`, with `uint8` predictions of
shape `[patches, H, W, channels]` on the scale of the targets, the full patch
size, and the dataset's channel names in order (`heprobench.io_h5.write_slide_h5`).
`heprobench infer` is called once per split (`--split valid`, `--split test`);
a runner that receives no split may write both. Validation predictions are
needed for the cell-level readout, which is trained on validation cells.

## 2. Registry entry

```json
{
  "methods": {
    "linear_rgb": {
      "display_name": "Linear RGB baseline",
      "paradigm": "per-pixel regression",
      "aliases": [],
      "tasks": {
        "train": {"entrypoint": "runner.py"},
        "infer": {"entrypoint": "runner.py"}
      }
    }
  }
}
```

Entry points are relative to the registry file. The registry is found through
`method.registry` in the experiment JSON or through the environment variable
`HEPROBENCH_METHOD_REGISTRY` (several files separated by `:`). A method
contributed to the benchmark is added to [`methods/registry.json`](../methods/registry.json),
where entry points are relative to the repository root. Names must not repeat a
registered name; `python -m heprobench list-methods` shows the built-in methods.

## 3. Experiment configuration

```json
{
  "schema_version": "heprobench_experiment_v1",
  "method": {"name": "linear_rgb", "registry": "registry.json"},
  "data": {
    "root_dir": "../new_dataset/toy",
    "csv_path": "../new_dataset/toy/splits/{split}.csv",
    "channel_names_file": "../new_dataset/toy/channel_names.json"
  },
  "train": {"seed": 0},
  "evaluation": {"cell": {"enabled": true, "annotations_csv": "../new_dataset/toy/cell_annotations.csv"}},
  "output": {"run_dir": "../../outputs/examples/linear_rgb"}
}
```

Sections `data`, `train`, `inference`, `model`, `runtime` and `output` are
passed to the runner unchanged; method-specific settings go into their own
section.

The framework sets only `train.batch_size` (from `--batch-size`). The runners
of the benchmarked methods read these shared `train` keys; a new runner should
use the same names where they apply:

| Key | Meaning | Notes |
| --- | --- | --- |
| `batch_size` | patches per step | all methods |
| `num_workers` | data-loader workers | all methods |
| `learning_rate` | learning rate | HEX: `lr`; Miphei-ViT, GigaTIME-Reg and DPT-FM: `learning_rate_g` |
| `seed` | random seed | |
| `epochs` or `max_steps` | training length | Pix2Pix and CycleGAN: `n_iters`; CUT: `total_iterations`; ROSIE: `total_iteration`; HistoPlexer: `total_steps` |

For a new method, use `batch_size`, `learning_rate`, `num_workers`, `seed` and
`epochs` or `max_steps`. One configuration per dataset is usual; shared settings can live in a
base file referenced by `"extends": ["base.json"]`.

## 4. Run, validate and evaluate

```bash
python -m heprobench train --config examples/new_method/experiment.json
python -m heprobench infer --config examples/new_method/experiment.json
python -m heprobench validate-submission --config examples/new_method/experiment.json \
  --pred-dir outputs/examples/linear_rgb/predictions/test
python -m heprobench evaluate --config examples/new_method/experiment.json \
  --pred-dir outputs/examples/linear_rgb/predictions --no-perceptual
python -m heprobench profile --config examples/new_method/experiment.json --output-dir outputs/examples/profile
```

The biological evaluation reads the cell tables written by `evaluate`
(`cell_metrics/cell_values_test.csv` and `cell_xgb_predictions_test.csv`); add
the method under `predictions` of the dataset's biology configuration
([Biological evaluation](biological_evaluation.md)), or pass it on the command
line, as here for the demo data:

```bash
P=../../outputs/crc_codex_demo/my_method/predictions/test/cell_metrics
python -m heprobench biology --config configs/crc_codex_demo/biology.json --method my_method \
  --set predictions.my_method.cells=$P/cell_values_test.csv \
  --set predictions.my_method.readout=$P/cell_xgb_predictions_test.csv \
  --output-dir outputs/crc_codex_demo/my_method/biology
```

`--method` restricts the evaluation to the named entries of `predictions`;
the paths are relative to the biology configuration. For the overview score,
append the method's metrics to the long results table of `heprobench rank`.
`heprobench profile` needs measurement scripts in the method directory
(`measure_params_flops.py`, `measure_infer_region_time.py`, see the benchmarked
methods); without them, report parameters, FLOPs per 2,048-pixel field of view
and inference time measured the same way.

To submit the method to the benchmark, see [CONTRIBUTING.md](../CONTRIBUTING.md).
