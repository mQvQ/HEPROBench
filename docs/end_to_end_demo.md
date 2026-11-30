# Demos

## CRC-CODEX demo

The demo data are six tissue regions of the public CRC-CODEX dataset
(Schürch et al., *Cell* 2020, CC BY 4.0). The script downloads them to
`data/crc_codex_demo/` when they are missing (`python scripts/download_crc_codex_demo.py`
does only this step) and checks every file against its `SHA256SUMS`.

```bash
bash run_crc_codex_demo.sh --device cuda:0                               # Pix2Pix and Miphei-ViT
bash run_crc_codex_demo.sh --device cuda:0 --method rosie --method cut   # selected methods
```

For each method the script trains, predicts the validation and test regions,
checks and evaluates the predictions, runs the biological evaluation and
preprocesses one raw region. It has succeeded when it exits with status 0 and
prints `Verification passed: N/N methods` and
`CRC-CODEX demo complete: outputs/crc_codex_demo`. The configurations in
`configs/crc_codex_demo/` shorten training, so the scores are far below those
of the benchmark.

## Requirements

Measured on one NVIDIA RTX 3090 (24 GB), with the weights already downloaded:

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

Disk: the environment takes about 7 GB plus about 5 GB of package caches; the
demo data 155 MB download and 340 MB unpacked; `outputs/crc_codex_demo/` about
7 GB when all ten method configurations are run; the CPU check below about
5.6 GB in `outputs/demo/`.

## Outputs

```text
outputs/crc_codex_demo/
  verification_summary.json       status of every step of every method
  <method>/predictions/<name>/
    valid/, test/                 one HDF5 file per region
    test/summary.json             image metrics
    test/cell_metrics/            cell-level metrics
  biology/                        biological evaluation
  preprocessing/                  preprocessing of the raw region
```

## Checks without a GPU

A synthetic fixture in `demo_data/` runs every method for one training step on
a CPU (HEX needs the MUSK package and takes about 10 minutes):

```bash
bash run_all_method_demos.sh --device cpu     # --method <name> for one method
bash run_evaluation_demo.sh                   # evaluation of generated predictions
```

Results are written to `outputs/demo/` and `outputs/full_evaluation_demo/`.

## Clinical demo

```bash
bash run_clinical_demo.sh cpu
```

Runs the clinical analyses on simulated patients; results in
`outputs/clinical_demo/`.

## Individual commands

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

`evaluate` receives the parent of `valid/` and `test/`, because the cell-level
classifiers are fitted on validation cells and scored on test cells.
