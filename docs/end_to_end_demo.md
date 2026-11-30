# Demos

## CRC-CODEX demo

The demo data are six tissue regions of the public CRC-CODEX dataset
(Schürch et al., *Cell* 2020, CC BY 4.0), processed with the repository
preprocessing: 262 H&E patches of 256 × 256 pixels with 12 normalized CODEX
channels (92 training, 48 validation and 122 test patches), cell masks, the
published cell types and cellular neighborhoods, a reference cell table of all
regions, and one region as registered raw images. The bundle (155 MB download, 340 MB unpacked) is
downloaded from Hugging Face to `data/crc_codex_demo/` when it is missing
(`python scripts/download_crc_codex_demo.py` does only this step); every file
is checked against its `SHA256SUMS`.

```bash
bash run_crc_codex_demo.sh --device cuda:0                                   # Pix2Pix and Miphei-ViT
bash run_crc_codex_demo.sh --device cuda:0 --method rosie --method cut       # any of the ten method names
```

For each selected method the script trains, predicts the validation and test
regions, checks the predictions with `validate-submission` and computes the
image and cell-level metrics. It then runs the
[biological evaluation](biological_evaluation.md) of the same methods and
processes the raw region with the [preprocessing pipeline](preprocessing.md);
`scripts/verify_crc_codex_demo_preprocessing.py` compares the result with the
values stored in the bundle and prints the differences; it has no pass or fail
line. With a libvips or libjpeg other than the versions that wrote the bundle,
the H&E tiles are not byte-identical (`n_identical_files` 0) and differ by a few
grey levels; the expected differences are listed in
[preprocessing](preprocessing.md). A run has succeeded when the script exits with
status 0 and prints `Verification passed: N/N methods` and
`CRC-CODEX demo complete: outputs/crc_codex_demo`.

### Run time

Measured on one NVIDIA RTX 3090 (24 GB) with the weights already downloaded;
each run includes the checksums, the biological evaluation and the
preprocessing of the raw region.

| Command | Wall time | Peak GPU memory |
| --- | --- | --- |
| `bash run_crc_codex_demo.sh --device cuda:0` (Pix2Pix and Miphei-ViT) | 12 min | 5.3 GiB |
| `--method histoplexer` | 8 min | 17.9 GiB |
| `--method cyclegan` | 7 min | 14.9 GiB |
| `--method cut` | 11 min | 22.8 GiB |
| `--method gigatime_original` | 8 min | 11.5 GiB |
| `--method gigatime_reg` | 5 min | 6.5 GiB |
| `--method rosie` | 14 min | 23.5 GiB |
| `--method hex` | 11 min | 8.6 GiB |
| `--method dpt_fm` | 4 min | 8.2 GiB |

Peak memory is the GPU memory in use by the process (`nvidia-smi`). CUT and
ROSIE use the batch sizes of the benchmark and need a GPU with 24 GB.

### Output folders

```text
outputs/crc_codex_demo/
  verification_summary.json          status and duration of every step of every method
  <method>/
    resolved_config.{train,infer}.json   configuration after inheritance and overrides
    native_*.json, native_*.yaml          configuration passed to the method's own code
    checkpoint(s)/                        trained weights (method-specific layout)
    predictions/<name>/
      valid/, test/                       one HDF5 file per region (submission format)
      test/summary.json                   image metrics, averaged (`primary_aggregation` holds the values of the benchmark tables)
      test/metrics_tile_channel.csv       image metrics per patch and channel
      test/metrics_slide.csv              per region; also metrics_slide_channel.csv
      test/cell_metrics/                  cell-level Pearson correlation and marker classification
  biology/                           cell types, neighborhoods, enrichment and scale analyses
  preprocessing/                     patches, QC, cell table and gates of the raw region
```

All ten method configurations together write about 7 GB, most of it checkpoints (HEX
2.6 GB, ROSIE 1.2 GB).

`<name>` is the prediction name of the method (`pix2pix`, `HistoPlexer`,
`cyclegan`, `CUT`, `Miphei-ViT`, `GigaTIME-Original`, `GigaTIME-Reg`, `ROSIE`,
`HEX`, `DPT-ctranspath`). The metrics are described in
[evaluation.md](evaluation.md) and [biological_evaluation.md](biological_evaluation.md).

### What the demo shortens

The configurations are in `configs/crc_codex_demo/`; each extends the
benchmark configuration of the method in `configs/experiments/` (DPT-FM:
`configs/foundation_models/ctranspath.json`) and changes only what is listed
here. The demo trains on 92 patches instead of the full
training set, so its scores are far below those of the benchmark.

| Method | Benchmark | Demo |
| --- | --- | --- |
| Pix2Pix | 100,000 iterations | 2,000 iterations |
| HistoPlexer | 100,000 steps, two processes | 600 steps, one process; the EMA generator (warm-up 5,000 steps) therefore equals the generator, and the final weights are used without the validation-based choice of inference weights |
| CycleGAN | batch 16, 100,000 iterations | batch 8 (batch 16 does not fit into 24 GB with 12 channels), 600 iterations |
| CUT | two processes × batch 8, 100,000 iterations (50,000 constant, 50,000 decay) | one process × batch 8, 600 iterations (300 constant, 300 decay) |
| Miphei-ViT | H-Optimus-0 encoder with pretrained weights, up to 100,000 steps | H0-mini encoder without pretrained weights (the H-Optimus weights need a Hugging Face account), up to 2,000 steps |
| GigaTIME | released checkpoint, no training | the published formulation (segmentation of binarized targets, BCE and Dice losses) trained from scratch for 100 epochs, because the released checkpoint needs a Hugging Face account |
| GigaTIME-Reg | up to 100,000 steps | up to 2,000 steps |
| ROSIE | 100,000 iterations, validation every 5,000 | 600 iterations, validation every 200 |
| HEX | MUSK encoder with pretrained weights; inference stride 14 | MUSK encoder without pretrained weights (they need a Hugging Face account); the full schedule of 120 epochs (600 steps on 92 patches); inference stride 28, so that each window fills a 28 × 28 block instead of a 14 × 14 block |
| DPT-FM | 15 frozen foundation models, most of them with restricted access | CTransPath (openly available), up to 2,000 steps |

Miphei-ViT, GigaTIME-Reg and DPT-FM keep the early stopping of the benchmark
(patience of 10 validation epochs); in the runs above they stopped after
260 to 340 steps.
All other settings, including batch sizes, losses, learning rates and model
selection, are those of the benchmark; only the number of data-loading workers
and the logging differ.

The evaluation uses the benchmark settings; LPIPS and DISTS are added with
`python scripts/run_all_method_demos.py --config-dir configs/crc_codex_demo --perceptual ...`.

## Checks without a GPU

A synthetic fixture in `demo_data/` (patches with 4 channels) runs every
method for one training step on a CPU, as a check of the installation and of
the method interfaces:

```bash
bash run_all_method_demos.sh --device cpu                   # all ten method configurations; --method <name> for one
bash run_evaluation_demo.sh                                 # evaluation of generated predictions
```

HEX needs the MUSK package (`pip install "git+https://github.com/lilab-stanford/MUSK.git"`);
without it the check reports `Verification failed: 9/10 methods`. HEX takes
about 10 minutes on a CPU, the other methods seconds to a few minutes; together
they write about 5.6 GB to `outputs/demo/` (2.6 GB of it HEX).

Results are written to `outputs/demo/` (`verification_summary.json`; a run with
`--method` replaces it with the summary of the selected methods) and
`outputs/full_evaluation_demo/`. The configurations are in `configs/demo/`.
The end-to-end test runs the same matrix (`HEPROBENCH_RUN_E2E=1 pytest -q
tests/test_end_to_end_demos.py`; `HEPROBENCH_E2E_DEVICE` selects the device).

## Clinical demo

```bash
bash run_clinical_demo.sh cpu
```

Survival and classification models, the comparison with H&E features, the
interpretable Cox model and the molecular associations on simulated patients
([clinical evaluation](clinical_evaluation.md)); results in
`outputs/clinical_demo/`.

## Individual commands

`run_crc_codex_demo.sh` calls the command-line interface; for one method:

```bash
python -m heprobench train --config configs/crc_codex_demo/rosie.json --device cuda:0
python -m heprobench infer --config configs/crc_codex_demo/rosie.json --split valid --device cuda:0
python -m heprobench infer --config configs/crc_codex_demo/rosie.json --split test --device cuda:0
python -m heprobench validate-submission --config configs/crc_codex_demo/rosie.json \
  --pred-dir outputs/crc_codex_demo/rosie/predictions/ROSIE/test --split test
python -m heprobench evaluate --config configs/crc_codex_demo/rosie.json \
  --pred-dir outputs/crc_codex_demo/rosie/predictions/ROSIE --no-perceptual
python -m heprobench biology --config configs/crc_codex_demo/biology.json --method rosie
```

`evaluate` receives the parent of `valid/` and `test/` because the cell-level
classifiers are fitted on validation cells and scored on test cells.
