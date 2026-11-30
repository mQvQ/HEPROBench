# Contributing to HEPROBench

Contributions of new virtual-staining methods, datasets and corrections to the
benchmark code are submitted through pull requests. The code and the
leaderboard are versioned; the results of the article correspond to version
1.0.0.

## Submitting a method

A submission consists of the method's predictions and its code.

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

The maintainers check the submitted predictions with `validate-submission`,
score them with the benchmark code (`python -m heprobench evaluate`) and add
the scores to the leaderboard. Scores computed by contributors are not used.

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
