---
name: add-method
description: Connect the user's own virtual staining model (H&E to multiplexed protein images) to HEPROBench - inspect their code, write the runner, registry entry and experiment configuration, check the method end to end on the CRC-CODEX demo data, and prepare a benchmark submission. Use when the user wants to add, plug in, wrap, benchmark or evaluate their own method or model in this repository.
argument-hint: "[path to the model code]"
---

# Add a method to HEPROBench

Read `docs/add_method.md`, `examples/new_method/runner.py` and
`docs/submission_format.md` first. Keep the user's model, losses and training
loop unchanged: the runner adapts configuration, data loading and output
format only. Tell the user briefly what you do at each step.

## 1. Environment and demo data

- The repository is installed (`AGENTS.md`, Setup) and `python -m pytest -q`
  passes.
- The demo data are in `data/crc_codex_demo/`; if not, run
  `python scripts/download_crc_codex_demo.py`.
- Use an idle GPU (`nvidia-smi`) or `cpu`.

## 2. Inspect the user's code

Find the code from the argument or ask for its location. Note, with file and
line: the model and how its output channel count is set; the training entry
point and settings; input size and H&E normalization; output activation and
scale; checkpoint format; how data are loaded; extra dependencies. Ask the user
only about what the code does not settle, in one message. HEPROBench fixes:
256 × 256 RGB patches, uint8 targets and predictions `[H, W, C]` on the 0–255
scale, channels in the order of `channel_names.json` (12 in the demo).

## 3. Scaffold

```bash
python scripts/scaffold_method.py <name>
python scripts/check_method.py --config configs/crc_codex_demo/<name>.json --device <device>
```

`<name>`: lower case, digits and underscores, not in
`python -m heprobench list-methods`. The check must pass with the template
body before the model is connected. Copy the user's code into
`methods/<name>/implementation/` without editing the original files.

## 4. Write the runner

Replace the template body in `methods/<name>/runner.py`, starting from one of:

- [pytorch_runner.py](pytorch_runner.py) when the model can be imported (fill
  the parts marked ADAPT);
- [cli_train_runner.py](cli_train_runner.py) when the method has its own
  training script that reads a CSV, and a predict function can be imported;
- the runners of the benchmarked methods (`methods/rosie/runner.py`,
  `methods/runner_utils.py`) when training and inference both run as native
  commands.

Rules: read all settings from the resolved configuration and resolve relative
paths against `_heprobench.source_config`; no absolute paths. `train` writes
the checkpoint under `output.run_dir` and uses the validation split only for
model selection, never the test split. `infer` writes `valid` and `test`
predictions at full size with `heprobench.io_h5.write_slide_h5`, honoring
`inference.split`. `--dry-run` prints the command and exits 0. Put a short
training length into `configs/crc_codex_demo/<name>.json`.

## 5. Check

```bash
python -m heprobench train --config configs/crc_codex_demo/<name>.json --dry-run
python scripts/check_method.py --config configs/crc_codex_demo/<name>.json --device <device>
```

Logs are in `<run_dir>/check_logs/`, the summary in `<run_dir>/check_method.json`.
Fix failures in the runner or configuration, not in `heprobench/`. Demo scores
are low; check that predictions are not constant (cell PCC clearly above 0).

## 6. Submission (only when the user wants to submit)

Go through `CONTRIBUTING.md`: code under `methods/<name>/implementation/` with
its origin and license in `UPSTREAM.md`; entry in `methods/registry.json`;
`configs/experiments/<name>.json` with the full training settings; a line in
`docs/methods.md`; `pytest` and `check_method.py` pass; test predictions
checked with `validate-submission` and hosted outside the repository; no data,
weights, machine paths or credentials in the commit. The user opens the pull
request.

Finally, report the files created or changed, the commands that passed, the
demo scores from `check_method.json`, and anything left open.
