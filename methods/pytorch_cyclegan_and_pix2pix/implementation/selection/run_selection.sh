#!/bin/bash
# Validation-selected CycleGAN replacement for one cohort:
#   1) diag_train.py for seeds 1-3 (batch 1, 30000 iterations, checkpoints every 5000),
#   2) cg_valcurve.py on every checkpoint (validation subset of at most 2000 patches),
#   3) select_checkpoint.py (highest validation slide-macro pixel PCC over all seeds and iterations),
#   4) cg_replace.py (valid/test inference with the selected checkpoint).
# For a formal run whose later checkpoints diverged, skip step 1 and run steps 2-4 on its checkpoint directory.
# usage: bash selection/run_selection.sh COHORT DIAG_DIR WORK_DIR FORMAL_PRED_ROOT -- <train.py options without --name/--checkpoints_dir>
set -euo pipefail
COHORT=$1; DIAG=$2; WORK=$3; FORMAL=$4; shift 4; [ "$1" = "--" ] && shift
PY=${PYTHON:-python}
cd "$(dirname "$0")/.."
for s in 1 2 3; do
  name=${COHORT}_diag_bs1_seed$s
  [ -f "$DIAG/ckpt/$name/iter_30000_net_G_A.pth" ] || $PY -u selection/diag_train.py "$DIAG/run/$name" $s 30000 -- "$@" \
      --name "$name" --checkpoints_dir "$DIAG/ckpt" --batch_size 1 --n_iters 30000 \
      --save_by_iter --save_epoch_freq 0 --save_latest_freq 100000000 --display_id 0 --no_html
  mkdir -p "$DIAG/valcurve"
  [ -f "$DIAG/valcurve/$name.json" ] || $PY -u selection/cg_valcurve.py "$DIAG/ckpt/$name" "$DIAG/valcurve/$name.json" 2000
done
set -- $($PY selection/select_checkpoint.py "$DIAG"/valcurve/${COHORT}_diag_bs1_seed*.json)
echo "selected $1 iter_$2 validation PCC $3"
$PY -u selection/cg_replace.py --cohort "$COHORT" --ckpt_dir "$1" --epoch "iter_$2" --formal_pred_root "$FORMAL" \
    --work_dir "$WORK" --note "max validation pixel PCC over 3 batch-1 runs x 6 checkpoints: $(basename "$1") iter_$2 $3"
