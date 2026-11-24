# Contributing to HEPROBench

HEPROBench accepts new virtual-staining methods, new datasets and corrections
to the benchmark code. Results on the leaderboard are versioned: each accepted
method or dataset produces a new release, and the leaderboards of earlier
releases stay available.

## Submitting a method

A submission consists of the method's code and its predictions.

1. **Code.** Add the method as described in [docs/add_method.md](docs/add_method.md):
   the implementation under `methods/<name>/implementation/`, a runner, a
   registry entry and an experiment configuration per dataset. The training and
   inference commands must run through `python -m heprobench train` and
   `python -m heprobench infer` without manual steps.
2. **Predictions.** For every public dataset, provide the test-set predictions
   in the HDF5 submission format ([docs/submission_format.md](docs/submission_format.md))
   and check them with

   ```bash
   python -m heprobench validate-submission --config <experiment.json> --pred-dir <predictions>
   ```

3. **Pull request.** Open a pull request with the code, the configurations, a
   short description of the method (architecture, objective, input size,
   training settings) and a link to the predictions. Do not commit data or
   weights.

## What the maintainers do

- **Reproduce.** The maintainers train and run the submitted code with the
  submitted configurations on the public datasets and compare the outputs with
  the submitted predictions.
- **Validate.** Predictions are checked with `validate-submission` and scored
  with `python -m heprobench evaluate` and the biological evaluation; scores
  computed by contributors are not used.
- **In-house cohorts.** The data of the in-house cohorts (STAD-mIHC,
  CRC-mIHC-P1 and CRC-mIHC-P2) are not public. The maintainers run the
  submitted code on these cohorts themselves, with the fixed splits of the
  benchmark, so methods cannot be tuned to their test sets.
- **Ranking.** The overview score combines all cohorts, metrics and transfer
  settings (`python -m heprobench rank`).

## Submitting a dataset

Prepare the dataset as described in [docs/add_dataset.md](docs/add_dataset.md),
including its preprocessing configuration and a public source with a license
that permits redistribution of the derived files. Open an issue first to agree
on the split and the marker panel.

## Code changes

- Run `pytest` before opening a pull request.
- Keep dataset-specific values in configuration files, not in code.
- Do not add paths of your machines, credentials, patient identifiers or data
  of non-public cohorts to the repository.
