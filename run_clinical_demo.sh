#!/usr/bin/env bash
set -euo pipefail
# PyTorch and XGBoost ship separate OpenMP runtimes on macOS; one thread avoids their clash.
[ "$(uname)" = "Darwin" ] && export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN=${PYTHON_BIN:-${PYTHON:-python}}
DEVICE=${1:-cpu}

"$PYTHON_BIN" scripts/prepare_clinical_demo_data.py
"$PYTHON_BIN" -m heprobench clinical \
  --config configs/demo/clinical/survival_he_only.json \
  --stage make-splits \
  --device "$DEVICE"

for CONFIG in \
  configs/demo/clinical/survival_he_only.json \
  configs/demo/clinical/survival_virtual.json \
  configs/demo/clinical/survival_fusion.json
do
  "$PYTHON_BIN" -m heprobench clinical \
    --config "$CONFIG" \
    --stage train \
    --stage infer \
    --stage evaluate \
    --device "$DEVICE"
done

"$PYTHON_BIN" -m heprobench clinical \
  --config configs/demo/clinical/classification_fusion.json \
  --stage make-splits \
  --stage train \
  --stage infer \
  --stage evaluate \
  --device "$DEVICE"

# Paired bootstrap of the change in C-index against H&E alone (deep models above).
"$PYTHON_BIN" -m heprobench clinical-analysis \
  --config configs/demo/clinical_analysis/compare_deep.json

# Interpretable Cox model on cell-level virtual features, with calibration.
"$PYTHON_BIN" -m heprobench clinical-analysis \
  --config configs/demo/clinical_analysis/interpretable_cox.json

# Molecular consistency with (synthetic) TCGA-format reference tables.
"$PYTHON_BIN" -m heprobench molecular --config configs/demo/clinical_analysis/molecular.json

echo "Clinical demo complete: outputs/clinical_demo"
