# Adding a method

A method brings its own implementation and a runner, and is registered in a
registry file; the framework code stays unchanged. The template is
[`examples/new_method/`](../examples/new_method) (a per-channel linear
regression from H&E RGB values).

## 1. Scaffold and check

```bash
python scripts/scaffold_method.py my_method
python scripts/check_method.py --config configs/crc_codex_demo/my_method.json --device cuda:0
```

`scaffold_method.py` writes `methods/my_method/runner.py` (a copy of the
template runner), `methods/my_method/registry.json` and
`configs/crc_codex_demo/my_method.json` for the CRC-CODEX demo data in
`data/crc_codex_demo/`. `check_method.py` runs `validate-data`, `train`,
`infer` on the validation and test splits, `validate-submission` and
`evaluate`, and writes `<run_dir>/check_method.json` and the logs in
`<run_dir>/check_logs/`. It passes with the template body; then replace the
body with the method's own code and run it again.

## 2. Runner

The runner is called as

```text
python runner.py train --config <run_dir>/resolved_config.train.json
python runner.py infer --config <run_dir>/resolved_config.infer.json
```

with `--dry-run` appended for `heprobench ... --dry-run` (print the command
and exit). The resolved configuration is the experiment JSON after `extends`,
command-line options and `--set` values: `--device` becomes `runtime.device`,
`--split` `inference.split`, `--batch-size` `train.batch_size` or
`inference.batch_size`, `--output-dir` `output.run_dir`. Relative paths refer
to the user's JSON, whose path is in `_heprobench.source_config`.

- **Input.** The patches listed in the split CSVs of the dataset
  ([dataset format](add_dataset.md#2-training-ready-format);
  `heprobench.config.load_dataset_config` and `heprobench.schema.load_records`):
  RGB H&E images and `uint8` target arrays `[H, W, C]`, channels in the order
  of `channel_names.json`. Train on the training and validation splits only.
- **Output.** `infer` writes one HDF5 file per slide and split in the
  [prediction format](submission_format.md) with
  `heprobench.io_h5.write_slide_h5`, e.g. `<run_dir>/predictions/{valid,test}/<slide>.h5`.
  Validation predictions are needed, because the cell-level readout is fitted
  on validation cells.

The runners of the benchmarked methods (`methods/<dir>/runner.py`,
`methods/runner_utils.py`) show how a native command line is built.

## 3. Registry entry and configuration

See [`examples/new_method/registry.json`](../examples/new_method/registry.json)
and [`examples/new_method/experiment.json`](../examples/new_method/experiment.json).
Entry points are relative to the registry file. The registry is found through
`method.registry` in the experiment JSON or the environment variable
`HEPROBENCH_METHOD_REGISTRY`. Names must not repeat a registered name
(`python -m heprobench list-methods`).

## 4. Run and evaluate

On the toy dataset of the template:

```bash
python examples/new_dataset/make_toy_dataset.py
python -m heprobench train --config examples/new_method/experiment.json
python -m heprobench infer --config examples/new_method/experiment.json
python -m heprobench validate-submission --config examples/new_method/experiment.json \
  --pred-dir outputs/examples/linear_rgb/predictions/test
python -m heprobench evaluate --config examples/new_method/experiment.json \
  --pred-dir outputs/examples/linear_rgb/predictions --no-perceptual
```

For the biological evaluation on the demo data:

```bash
P=../../outputs/crc_codex_demo/my_method/predictions/test/cell_metrics
python -m heprobench biology --config configs/crc_codex_demo/biology.json --method my_method \
  --set predictions.my_method.cells=$P/cell_values_test.csv \
  --set predictions.my_method.readout=$P/cell_xgb_predictions_test.csv \
  --output-dir outputs/crc_codex_demo/my_method/biology
```

To submit predictions to the leaderboard, see [CONTRIBUTING.md](../CONTRIBUTING.md).
