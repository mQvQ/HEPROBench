---
name: add-method
description: Connect the user's own virtual staining model (H&E to multiplexed protein images) to HEPROBench - inspect their code, write the runner, registry entry and experiment configuration, check the method end to end on the CRC-CODEX demo data, and prepare a benchmark submission. Use when the user wants to add, plug in, wrap, benchmark or evaluate their own method or model in this repository.
argument-hint: "[path to the model code]"
---

# Add a method to HEPROBench

The contract between a method and HEPROBench is described in
`docs/add_method.md`; read it first, together with
`examples/new_method/runner.py` (a runner that runs end to end) and
`docs/submission_format.md`. This skill adds the order of work, the questions
to ask, and the checks. Keep the user's model, losses and training loop
unchanged: the runner adapts configuration, data loading and output format only.

Work through the steps in order and tell the user briefly what you do at each.

## 1. Environment and demo data

- The repository must be installed (`AGENTS.md`, Setup) and
  `python -m pytest -q` must pass.
- The demo bundle must be at `data/crc_codex_demo/`. If it is missing, run
  `python scripts/download_crc_codex_demo.py`.
- Pick the device as in `AGENTS.md` (an idle GPU, or `cpu`).

## 2. Inspect the user's code

Find the code from the argument or ask for its location. Read it and fill this
table, citing file and line for each entry:

| Item | What to find |
| --- | --- |
| Model | class or factory, constructor arguments, number of output channels and how it is set |
| Training entry point | script, function or command line that trains; its arguments |
| Training settings | loss, optimizer, learning rate, schedule, batch size, epochs or steps, augmentation, model selection |
| Input | patch size used in training and at inference, crops, H&E normalization (mean and SD, scale) |
| Output | activation and scale of the predictions (e.g. sigmoid of intensity / 255), channel order |
| Checkpoint | what is saved (state dict, full model, extra keys) and how it is loaded |
| Data loading | what the code expects on disk (CSV, folders, HDF5) |
| Dependencies | packages beyond `requirements-full.txt` |

Ask the user only about entries that the code does not settle, in one message,
and say what you inferred for the rest. Typical open points: which of several
entry points is the real one; the input size when it is not fixed in the code;
how the output channels map onto the dataset's markers when the count is fixed;
the checkpoint format when no loading code exists. Do not ask about anything
HEPROBench fixes: patches are 256 x 256 RGB, targets and predictions are uint8
`[H, W, C]` on the 0-255 scale of the normalized targets, channels in the order
of the dataset's `channel_names.json` (the demo has 12).

## 3. Scaffold

```bash
python scripts/scaffold_method.py <name>
```

`<name>`: lower case, digits and underscores, not a registered name
(`python -m heprobench list-methods`). It writes `methods/<name>/runner.py`
(the template runner, which already runs end to end), `methods/<name>/registry.json`
and `configs/crc_codex_demo/<name>.json`. Copy the user's code into
`methods/<name>/implementation/` without editing the original files.

Run `python scripts/check_method.py --config configs/crc_codex_demo/<name>.json --device <device>`
once now: it must pass with the template body, which shows that data, registry
and configuration are wired correctly before the model is connected.

## 4. Write the runner

Replace the template body in `methods/<name>/runner.py`. Three patterns:

- **In-process** (the model is importable): start from
  [pytorch_runner.py](pytorch_runner.py) in this skill directory and fill the
  parts marked ADAPT: `build_model`, `to_input` (the method's own H&E
  normalization), `to_target` and `to_uint8` (inverse scales of each other),
  the call of the training loop and the checkpoint format.
- **Native command** (the method has its own training script that should run
  unchanged): build its command line from the configuration, as the runners of
  the benchmarked methods do (`methods/rosie/runner.py`,
  `methods/pytorch_cyclegan_and_pix2pix/runner.py`, helpers in
  `methods/runner_utils.py`), and write a small adapter that
  presents the HEPROBench split CSVs in the format the script reads.
- **Own training CLI, in-process inference** (the training script builds its
  own data loader from a CSV, and the model and a predict function can be
  imported): start from [cli_train_runner.py](cli_train_runner.py) in this
  skill directory. `train` writes the train and valid records as the CSV the
  script reads and runs the script unchanged; `infer` loads the checkpoint and
  calls the method's predict function. If that function already returns uint8
  `[H, W, C]` on the 0-255 scale, no `to_input` or `to_uint8` is needed.

Rules for both:

- Read every setting from the resolved configuration: shared keys under
  `train` (names in `docs/add_method.md`, section 3), `inference`, `model`,
  `runtime`, `output`; method-specific keys under a section named after the
  method. Resolve relative paths against
  `_heprobench.source_config`. No absolute paths in code or configurations.
- `train` writes the checkpoint under `output.run_dir` (or
  `model.checkpoint_path`). Use the validation split only for model selection,
  never the test split.
- `infer` predicts every patch of the split at full size (256 x 256) and writes
  one HDF5 file per slide with `heprobench.io_h5.write_slide_h5`, records in the
  order of `group_by_slide`. Honor `inference.split` (set by `--split`);
  without it write `valid` and `test`. Validation predictions are required:
  the cell-level readout is fitted on validation cells.
- `--dry-run` prints what would run and exits 0 without loading data or models.
- Put the demo training length (a few minutes) and batch size into
  `configs/crc_codex_demo/<name>.json`; keep the method's own defaults for the
  benchmark configuration.

## 5. Dry run

```bash
python -m heprobench train --config configs/crc_codex_demo/<name>.json --dry-run
python -m heprobench infer --config configs/crc_codex_demo/<name>.json --dry-run
```

## 6. End to end on the demo data

```bash
python scripts/check_method.py --config configs/crc_codex_demo/<name>.json --device <device>
```

It runs validate-data, train, infer on `valid` and `test`, validate-submission
of both and evaluate, and prints one line per step and then the test cell
PCC and AUROC. It scores only predictions written by its own `infer` steps,
not files left from an earlier run. Logs of each step are in
`<run_dir>/check_logs/<step>.log`; the summary with the cell-level Pearson
correlation and AUROC is `<run_dir>/check_method.json`. Fix failures in the
runner or configuration, not in `heprobench/`. A short demo run gives low
scores; check only that predictions are not constant (cell PCC clearly above 0)
and are in the expected range. For the biological evaluation of the method:

```bash
P=../../outputs/crc_codex_demo/<name>/predictions/test/cell_metrics
python -m heprobench biology --config configs/crc_codex_demo/biology.json --method <name> \
  --set predictions.<name>.cells=$P/cell_values_test.csv \
  --set predictions.<name>.readout=$P/cell_xgb_predictions_test.csv \
  --output-dir outputs/crc_codex_demo/<name>/biology
```

## 7. Submission to the benchmark

Only when the user wants to submit. Go through `CONTRIBUTING.md` with them:

- [ ] Code under `methods/<name>/implementation/`, with the license and origin
      of the upstream code added to `UPSTREAM.md`.
- [ ] Entry in `methods/registry.json` (entry points relative to the repository
      root, `source` with upstream URL and commit), instead of the local
      `methods/<name>/registry.json`.
- [ ] `configs/experiments/<name>.json` with the full training settings of the
      method (not the demo settings), following the files already there.
- [ ] A section in `docs/methods.md`: architecture, objective, input size,
      training settings, checkpoint selection.
- [ ] `python -m heprobench train` and `infer` run without manual steps;
      `python scripts/check_method.py` passes on the demo data; `pytest` passes.
- [ ] Test predictions for every public dataset, checked with
      `python -m heprobench validate-submission`, hosted outside the repository.
- [ ] No data, weights, predictions, machine paths or credentials in the commit.
- [ ] Pull request with the description above and the link to the predictions
      (opened by the user).

## Report to the user

List the files created or changed, the commands that passed, the demo scores
from `check_method.json`, what was inferred and what the user confirmed, and
anything left open.
