# Demos

The native demo matrix verifies that every registered method can use the same
external workflow:

```text
JSON config
  -> unified train
  -> method checkpoint
  -> unified valid/test inference
  -> HDF5 contract validation
  -> image, slide-macro, and cell evaluation
```

Three data layers use the same configurations and commands:

| Data | Configurations | Content |
| --- | --- | --- |
| `demo_data/` (in the repository) | `configs/demo/` | synthetic fixture for fast tests |
| `data/crc_codex_patches/` | `configs/crc_codex_patches_demo/` | 12 CRC-CODEX patch pairs, 4 channels, masks and cell table (hosted, checksummed) |
| `data/crc_codex_demo/` | `configs/crc_codex_demo/` | six whole CRC-CODEX regions with 12 channels, published cell types and neighborhoods, a reference cell table of all regions, and one region as registered raw images |

All demo settings shorten training; demo scores are not benchmark results.

## CRC-CODEX patches

```bash
python scripts/download_crc_codex_demo.py          # pinned revision, checks SHA256SUMS
bash run_all_method_demos.sh --config-dir configs/crc_codex_patches_demo --device cuda:0
```

Outputs are written under `outputs/crc_codex_patches_demo/`.
(`configs/reviewer_demo` and `scripts/download_crc_codex_reviewer_demo.py`
remain as aliases.)

## CRC-CODEX regions

Unpack the demo bundle so that its directory is `data/crc_codex_demo/`:

```bash
mkdir -p data
tar -xzf heprobench_crc_codex_demo_v2.tar.gz -C data
mv data/heprobench_crc_codex_demo_v2 data/crc_codex_demo
```

and run

```bash
bash run_crc_codex_demo.sh --device cuda:0                     # Pix2Pix and Miphei-ViT
bash run_crc_codex_demo.sh --device cuda:0 --method rosie      # any registered method with a config in configs/crc_codex_demo/
```

The script checks every file against the bundle's `SHA256SUMS`, trains and
evaluates the selected methods, runs the [biological evaluation](biological_evaluation.md)
on their predicted test cells (`configs/crc_codex_demo/biology.json`), and
processes the raw region with `configs/crc_codex_demo/preprocessing.json`;
`scripts/verify_crc_codex_demo_preprocessing.py` then compares the produced
normalized tiles, patch QC values, H&E tiles and cell means with the values
stored in the bundle. The bundle is built by `scripts/prepare_crc_codex_demo.py`
from the output of the repository preprocessing on all CRC-CODEX cores.

## Environment

```bash
conda env create -f environment.yml
conda activate heprobench
pip install "git+https://github.com/lilab-stanford/MUSK.git"   # HEX only
```

MUSK is part of the HEX architecture, not a separate method or DPT-FM
encoder. The HEX demo builds the model without pretrained MUSK weights; the
HistoPlexer demo builds its frozen VGG19 without downloading weights.

## Run all methods

Choose an available GPU explicitly when running the full matrix:

```bash
bash run_all_method_demos.sh --device cuda:0
```

The command sequentially runs the following JSONs:

| Method | Demo JSON | Prediction directory name |
| --- | --- | --- |
| ROSIE | `configs/demo/rosie.json` | `ROSIE` |
| CUT | `configs/demo/cut.json` | `CUT` |
| Pix2Pix | `configs/demo/pix2pix.json` | `pix2pix` |
| CycleGAN | `configs/demo/cyclegan.json` | `cyclegan` |
| HistoPlexer | `configs/demo/histoplexer.json` | `HistoPlexer` |
| GigaTIME | `configs/demo/gigatime_original.json` | `GigaTIME-Original` |
| GigaTIME regression | `configs/demo/gigatime_reg.json` | `GigaTIME-Reg` |
| Miphei-ViT | `configs/demo/miphei_vit.json` | `Miphei-ViT` |
| DPT-FM H0-mini | `configs/demo/dpt_fm_h0-mini.json` | `DPT-h0-mini` |
| HEX | `configs/demo/hex.json` | `HEX` |

Passing `--config-dir configs/crc_codex_patches_demo` selects the corresponding JSONs
under that directory while retaining the same method order and artifact
checks. The normal default remains `configs/demo` for offline synthetic tests.

The script records every attempted command and exits non-zero if any method or
artifact contract fails. The machine-readable report is written to:

```text
outputs/demo/verification_summary.json
```

By default LPIPS/DISTS are skipped so the matrix tests the training and data
contracts quickly while retaining RMSE, PSNR, SSIM, diagnostic image metrics,
slide aggregation, cell PCC, and XGBoost classification. Enable optional paths
with:

```bash
bash run_all_method_demos.sh --device cuda:0 --perceptual
bash run_all_method_demos.sh --device cuda:0 --profile
```

`--profile` runs each native efficiency profiler and attaches its report to the
corresponding evaluation summary. It is hardware-dependent and substantially
slower than the default smoke matrix.

One method can be selected while developing an implementation:

```bash
bash run_all_method_demos.sh --device cuda:0 --method rosie
bash run_all_method_demos.sh --device cuda:0 --method hex
```

Existing checkpoints or predictions can be audited without retraining:

```bash
bash run_all_method_demos.sh \
  --device cuda:0 \
  --skip-train \
  --skip-infer
```

## Equivalent individual commands

ROSIE illustrates the exact sequence used for every method:

```bash
python -m heprobench train \
  --config configs/demo/rosie.json \
  --device cuda:0

python -m heprobench infer \
  --config configs/demo/rosie.json \
  --split valid \
  --device cuda:0

python -m heprobench infer \
  --config configs/demo/rosie.json \
  --split test \
  --device cuda:0

python -m heprobench validate-submission \
  --config configs/demo/rosie.json \
  --pred-dir outputs/demo/rosie/predictions/ROSIE/valid \
  --split valid

python -m heprobench validate-submission \
  --config configs/demo/rosie.json \
  --pred-dir outputs/demo/rosie/predictions/ROSIE/test \
  --split test

python -m heprobench evaluate \
  --config configs/demo/rosie.json \
  --pred-dir outputs/demo/rosie/predictions/ROSIE \
  --no-perceptual
```

The parent prediction directory is passed to `evaluate` because cell
classification fits on `valid/` cell features and scores on `test/` cell
features.

## Automated regression test

The native E2E test is opt-in because it needs the full dependency stack, a GPU
for HEX, and several gigabytes of generated model artifacts under `outputs/`:

```bash
HEPROBENCH_RUN_E2E=1 \
HEPROBENCH_E2E_DEVICE=cuda:0 \
pytest -q tests/test_end_to_end_demos.py
```

Normal unit tests remain fast and do not start native model training.
