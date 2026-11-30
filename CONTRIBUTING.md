# Contributing to HEPROBench

Contributions are submitted through pull requests. The code and the
leaderboard are versioned.

## Submitting a method

1. Add the method's code as described in [docs/add_method.md](docs/add_method.md),
   so that it runs through `python -m heprobench train` and `infer`.
2. Write the test-set predictions for the public datasets in the
   [prediction format](docs/submission_format.md) and check them with
   `python -m heprobench validate-submission --config <experiment.json> --pred-dir <predictions> --split test`.
3. Open a pull request with the code, the configurations, a short description
   of the method and a link to the predictions. Do not commit data or weights.

The maintainers validate the predictions, score them with the benchmark code
and add the scores to the leaderboard.

## Code changes

Run `pytest` before opening a pull request. Do not add machine paths,
credentials, patient identifiers or non-public data to the repository.
