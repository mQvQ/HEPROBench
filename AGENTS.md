# HEPROBench: instructions for coding agents

Run all commands from the repository root.

## Setup

```bash
conda env create -f environment.yml
conda activate heprobench
```

Or, in a Python 3.11 environment: `pip install -r requirements-full.txt` and
`pip install -e .`. Both pin `torch==2.6.0` and `torchvision==0.21.0` (PyPI
wheels for CUDA 12.4 on Linux). If `python -c "import torch; print(torch.cuda.is_available())"`
prints `False` on a GPU machine, install these two versions for the machine's
CUDA version from https://pytorch.org/get-started/previous-versions/ and rerun
the `pip install` commands. HEX needs
`pip install "git+https://github.com/lilab-stanford/MUSK.git"`.

Check: `python -m pytest -q` (no data or GPU needed) ends with `passed` and a
few `skipped` tests.

## Demos

Pass `--device cuda:<index>` and pick a GPU that `nvidia-smi` shows as idle.
Run times, GPU memory and disk space are in `docs/end_to_end_demo.md`.

```bash
bash run_crc_codex_demo.sh --device cuda:0                  # Pix2Pix and Miphei-ViT
bash run_crc_codex_demo.sh --device cuda:0 --method rosie   # any method name
bash run_all_method_demos.sh --device cpu                   # every method, one step, synthetic data
bash run_clinical_demo.sh cpu                               # clinical analyses, simulated patients
```

Method names: `pix2pix`, `histoplexer`, `cyclegan`, `cut`, `miphei_vit`,
`gigatime_original`, `gigatime_reg`, `rosie`, `hex`, `dpt_fm`.

Success: exit status 0, and the last lines include
`Verification passed: N/N methods` and `CRC-CODEX demo complete: outputs/crc_codex_demo`
(CRC-CODEX demo) or `Clinical demo complete: outputs/clinical_demo` (clinical
demo). Demo scores are far below those of the benchmark; that is expected.

## Pitfalls

- macOS: set `OMP_NUM_THREADS=1` when calling `python -m heprobench evaluate`
  directly (the shell scripts do this).
- The demos need no Hugging Face token. Do not ask for or store `HF_TOKEN`
  unless the user wants to run gated foundation-model weights.
- First runs download open weights (VGG19, ConvNeXt-Small, CTransPath); without
  internet access HistoPlexer, ROSIE and DPT-FM fail.
- `data/` and `outputs/` are ignored by Git. Never commit data, weights or
  predictions.

## Adding a method

Follow `docs/add_method.md`:

```bash
python scripts/scaffold_method.py <name>
python scripts/check_method.py --config configs/crc_codex_demo/<name>.json --device cuda:0
```

Submission to the leaderboard: `CONTRIBUTING.md`.
