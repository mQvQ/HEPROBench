# HEPROBench: instructions for coding agents

HEPROBench trains and evaluates virtual staining methods, which predict
multiplexed protein images (CODEX, IMC, mIHC) from H&E images, under one
protocol. The repository holds the code of the eight benchmarked methods, of
the released GigaTIME model and of DPT-FM (ten method configurations in all),
the preprocessing, the image, cell-level, biological and clinical evaluation,
and the demos below.

## Setup

Run all commands from the repository root.

With conda (Python 3.11 from conda-forge; PyTorch 2.6.0 and all other packages
from PyPI):

```bash
conda env create -f environment.yml
conda activate heprobench
```

With pip, in a Python 3.11 environment:

```bash
pip install -r requirements-full.txt
pip install -e .
```

`requirements-full.txt` pins `torch==2.6.0` and `torchvision==0.21.0`; the PyPI
wheels are built for CUDA 12.4 on Linux. If `nvidia-smi` reports an older CUDA
version, or `python -c "import torch; print(torch.cuda.is_available())"` prints
`False` on a GPU machine, install these two versions for the machine's CUDA
version from https://pytorch.org/get-started/previous-versions/ and rerun the
`pip install` commands.

Optional extras:

- HEX: `pip install "git+https://github.com/lilab-stanford/MUSK.git"`.
- Preprocessing of raw images: `pip install -r requirements-preprocessing.txt`
  (VALIS, DeepCell, OpenSlide and StarDist are listed there as comments, are
  installed separately and are not needed for any demo).

Check the installation with `python -m pytest -q` (about a minute, no data or
GPU needed). It ends with `passed` and a few `skipped` tests (optional
packages, and the end-to-end test that runs only with `HEPROBENCH_RUN_E2E=1`).

## Choosing the device

Pass `--device cuda:<index>`. On a shared machine, pick a GPU that
`nvidia-smi` shows as idle. The quick-start demo needs about 6 GB of GPU
memory and takes about 12 minutes on an RTX 3090; CUT and ROSIE need a 24 GB
GPU (all values in `docs/end_to_end_demo.md`).

Without a GPU, run the checks that work on CPU: `python -m pytest -q`,
`bash run_all_method_demos.sh --device cpu` (all ten method configurations on
a synthetic fixture in `demo_data/`, one training step each; HEX needs MUSK and takes about
10 minutes on a CPU),
`bash run_evaluation_demo.sh` and `bash run_clinical_demo.sh cpu`. The
CRC-CODEX demo accepts `--device cpu` but trains for a long time on a CPU.

## Quick-start demo (real data, GPU)

```bash
bash run_crc_codex_demo.sh --device cuda:0                       # Pix2Pix and Miphei-ViT
bash run_crc_codex_demo.sh --device cuda:0 --method rosie        # any of the ten method names
```

Method names: `pix2pix`, `histoplexer`, `cyclegan`, `cut`, `miphei_vit`,
`gigatime_original`, `gigatime_reg`, `rosie`, `hex`, `dpt_fm`. The script
downloads the demo bundle to `data/crc_codex_demo/` if it is missing
(`python scripts/download_crc_codex_demo.py` does only the download)
and checks every file against its `SHA256SUMS`.

Success:

- the script exits with status 0; the last lines include
  `Verification passed: N/N methods` and
  `CRC-CODEX demo complete: outputs/crc_codex_demo`;
- `outputs/crc_codex_demo/verification_summary.json` has `"status": "passed"`;
- per method, `outputs/crc_codex_demo/<method>/predictions/<name>/test/summary.json`
  and `.../test/cell_metrics/cell_pcc_summary.json` exist;
- `outputs/crc_codex_demo/biology/biology_manifest.json` and
  `outputs/crc_codex_demo/preprocessing/preprocessing_manifest.json` exist.

Wall times per method (4 to 14 minutes on one RTX 3090) are listed in
`docs/end_to_end_demo.md`, together with what the demo shortens. Demo scores are far below those of fully trained
models; that is expected.

## Clinical demo (simulated patients, CPU)

```bash
bash run_clinical_demo.sh cpu
```

Success: exit status 0 and the last line `Clinical demo complete: outputs/clinical_demo`.

## Known pitfalls

- macOS: PyTorch and XGBoost load separate OpenMP runtimes. The shell scripts
  set `OMP_NUM_THREADS=1` on macOS; set it as well when calling
  `python -m heprobench evaluate` directly.
- HEX fails at import without the MUSK package (see Setup).
- Foundation models with restricted access on Hugging Face (H-Optimus-0,
  H0-mini, UNI, Virchow2, CONCH, MUSK weights and others) read a token from the
  environment variable `HF_TOKEN`, and the account must have accepted the
  model's terms. The demos use none of them: Miphei-ViT and HEX are built
  without pretrained encoder weights, and DPT-FM uses the openly available
  CTransPath encoder. Do not ask for or store a token unless the user wants to
  run with gated weights.
- The download of the demo bundle needs no account; the Hugging Face warning
  about unauthenticated requests is harmless.
- First runs download open weights: VGG19 (548 MB, HistoPlexer), ConvNeXt-Small
  (ROSIE) and CTransPath (DPT-FM). Without internet access these methods fail.
- In a copy without `.git`, the Miphei-ViT, GigaTIME-Reg and DPT-FM training
  logs contain `fatal: not a git repository` and the usage text of `git diff`.
  This is harmless (the training code records the Git state).
- Disk: `outputs/crc_codex_demo/` grows to about 7 GB when all ten method
  configurations are run (HEX checkpoint 2.6 GB, ROSIE 1.2 GB); the demo
  bundle takes 340 MB; the CPU check of all ten writes about 5.6 GB to
  `outputs/demo/`.
- `data/` and `outputs/` are ignored by Git. Never commit data, weights or
  predictions.

## Adding a method

Follow `docs/add_method.md`. `python scripts/scaffold_method.py <name>` creates
the runner, registry entry and experiment configuration;
`python scripts/check_method.py --config <config> --device cuda:0` runs the
whole contract (train, infer, validate-submission, evaluate) and reports each
step. Submission to the benchmark: `CONTRIBUTING.md`.

## Where things are documented

| Topic | File |
| --- | --- |
| Overview and installation | `README.md`, `docs/overview.md` |
| Demos and their output folders | `docs/end_to_end_demo.md` |
| Command-line reference | `docs/unified_cli.md` |
| Data and prediction formats | `docs/data_format.md`, `docs/submission_format.md` |
| Preprocessing | `docs/preprocessing.md` |
| Evaluation | `docs/evaluation.md`, `docs/biological_evaluation.md`, `docs/clinical_evaluation.md` |
| Methods and their settings | `docs/methods.md`, `configs/experiments/` |
| New datasets and methods | `docs/add_dataset.md`, `docs/add_method.md`, `CONTRIBUTING.md` |
