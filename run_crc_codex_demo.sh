#!/usr/bin/env bash
# CRC-CODEX demo on whole regions: methods -> evaluation -> biological evaluation,
# and preprocessing of one region from its registered raw images.
#
# Usage: bash run_crc_codex_demo.sh [--device cuda:0] [--method pix2pix --method miphei_vit ...]
# Without --method, Pix2Pix and Miphei-ViT are run; method names are those of methods/registry.json.
# The demo bundle is read from data/crc_codex_demo/ and downloaded there when it is
# missing; every file is checked against the bundle's SHA256SUMS first.
set -euo pipefail
# PyTorch and XGBoost ship separate OpenMP runtimes on macOS; one thread avoids their clash.
[ "$(uname)" = "Darwin" ] && export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$repo_dir"
python_bin="${PYTHON:-python}"
bundle=data/crc_codex_demo

device=cpu
methods=()
while [ $# -gt 0 ]; do
  case "$1" in
    --device) device="$2"; shift 2 ;;
    --method) methods+=("--method" "$2"); shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[ ${#methods[@]} -eq 0 ] && methods=(--method pix2pix --method miphei_vit)

if [ -d "$bundle" ]; then
  "$python_bin" scripts/download_crc_codex_demo.py --verify "$bundle"
else
  "$python_bin" scripts/download_crc_codex_demo.py --regions
fi

# 1. Methods: train, valid/test inference, submission validation, image and cell evaluation.
"$python_bin" scripts/run_all_method_demos.py --config-dir configs/crc_codex_demo --device "$device" \
  --summary outputs/crc_codex_demo/verification_summary.json "${methods[@]}"

# 2. Biological evaluation of the predicted test cells of the same methods.
"$python_bin" -m heprobench biology --config configs/crc_codex_demo/biology.json "${methods[@]}"

# 3. Preprocessing of one region from the registered H&E and raw CODEX channels.
"$python_bin" -m heprobench preprocess --config configs/crc_codex_demo/preprocessing.json \
  --set dataset.root_dir="$(cd "$bundle" && pwd)/raw"
"$python_bin" scripts/verify_crc_codex_demo_preprocessing.py --bundle "$bundle" \
  --output outputs/crc_codex_demo/preprocessing

echo "CRC-CODEX demo complete: outputs/crc_codex_demo"
