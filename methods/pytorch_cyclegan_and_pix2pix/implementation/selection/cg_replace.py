#!/usr/bin/env python3
"""Inference (and optional evaluation) with a validation-selected CycleGAN checkpoint.

The inference config is the formal CycleGAN prediction's own saved config (``meta.config_json`` of
one of its H5 files), with only checkpoints_dir/name/epoch, the split and the output location
changed. Inference runs the unchanged ``sp_infer.py`` for the valid and test splits, followed by a
coverage check (every CSV row predicted exactly once). An optional evaluation command is run
afterwards. Formal outputs are never touched. Stages are resumable.

usage: python selection/cg_replace.py --cohort COHORT --ckpt_dir CKPT_DIR --epoch EPOCH \\
         --formal_pred_root FORMAL_ROOT --work_dir WORK_DIR [--gpu 0] [--note NOTE] \\
         [--eval_command "bash /path/to/eval.sh --pred-root {pred_root} --out-root {out_root}"]
  CKPT_DIR          experiment directory holding <EPOCH>_net_G_A.pth (e.g. iter_30000)
  FORMAL_ROOT       prediction directory of the formal run (contains test/**/*.h5)
  WORK_DIR          output directory; predictions go to WORK_DIR/predictions/<cohort>/cycle_gan_replace
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import h5py

IMPLEMENTATION = Path(__file__).resolve().parents[1]

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--cohort', required=True)
ap.add_argument('--ckpt_dir', required=True, type=Path)
ap.add_argument('--epoch', required=True)
ap.add_argument('--formal_pred_root', required=True, type=Path)
ap.add_argument('--work_dir', required=True, type=Path)
ap.add_argument('--gpu', default='0')
ap.add_argument('--note', default='')
ap.add_argument('--python', default=sys.executable)
ap.add_argument('--eval_command', default=None,
                help='optional command template with {pred_root} and {out_root} placeholders')
args = ap.parse_args()

cohort, ckdir, epoch, gpu, note = args.cohort, args.ckpt_dir.resolve(), args.epoch, args.gpu, args.note
W = args.work_dir.resolve(); J = W / cohort; J.mkdir(parents=True, exist_ok=True)
EXP = W / 'predictions' / cohort / 'cycle_gan_replace'
env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', PYTHONUNBUFFERED='1',
           PYTHONPATH=os.pathsep.join([str(IMPLEMENTATION), os.environ.get('PYTHONPATH', '')]))


def status(**x):
    q = J / 'status.tmp'; q.write_text(json.dumps(dict(at=time.time(), pid=os.getpid(), cohort=cohort, **x), indent=2)); q.replace(J / 'status.json')


def done(s): return (J / f'{s}.complete.json').exists()


def mark(s, **x): (J / f'{s}.complete.json').write_text(json.dumps(dict(at=time.time(), **x), indent=2))


stage = 'setup'
try:
    assert (ckdir / f'{epoch}_net_G_A.pth').exists(), ckdir / f'{epoch}_net_G_A.pth'
    formal = sorted(glob.glob(str(args.formal_pred_root / 'test' / '**' / '*.h5'), recursive=True))[0]
    with h5py.File(formal, 'r') as h: cfg = json.loads(h['meta'].attrs['config_json'])
    cfg.update(checkpoints_dir=str(ckdir.parent), name=ckdir.name, epoch=epoch, split='both', gpu_ids='0', overwrite=False,
               out_root=str(EXP.parent), method_name=EXP.name)
    (J / 'infer.json').write_text(json.dumps(cfg, indent=2))
    (J / 'selection.json').write_text(json.dumps(dict(checkpoint=str(ckdir / f'{epoch}_net_G_A.pth'), note=note, formal_template=formal), indent=2))
    if not done('infer'):
        stage = 'infer'; status(state='running', stage=stage)
        with open(J / 'infer.log', 'a') as log:
            subprocess.run([args.python, '-u', str(IMPLEMENTATION / 'sp_infer.py'), '--config', str(J / 'infer.json')], cwd=str(IMPLEMENTATION), env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, check=True)
        cov = {}
        for sp in ['valid', 'test']:
            csvp = cfg['csv_path'].format(split=sp); col = (cfg.get('csv_columns') or {}).get('target_path', 'target_path')
            exp = [r[col].strip() for r in csv.DictReader(open(csvp))]; seen = []
            for f in glob.glob(str(EXP / sp / '**' / '*.h5'), recursive=True):
                with h5py.File(f, 'r') as h: seen += [t.decode() if isinstance(t, bytes) else t for t in h['data/target_paths'][:]]
            cov[sp] = dict(n_expected=len(exp), n_seen=len(seen), n_unique=len(set(seen)), missing=len(set(exp) - set(seen)), extra=len(set(seen) - set(exp)))
            if not (cov[sp]['n_seen'] == cov[sp]['n_unique'] == len(exp) and cov[sp]['missing'] == 0 and cov[sp]['extra'] == 0): raise RuntimeError(f'coverage {sp} {cov[sp]}')
        (J / 'coverage.json').write_text(json.dumps(cov, indent=2)); mark('infer', coverage=cov)
    if args.eval_command and not done('eval'):
        stage = 'eval'; status(state='running', stage=stage)
        command = args.eval_command.format(pred_root=str(EXP), out_root=str(W / 'eval' / cohort))
        with open(J / 'eval.log', 'a') as log:
            subprocess.run(command, shell=True, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, check=True)
        mark('eval')
    status(state='complete', stage='complete')
except Exception as e:
    status(state='failed', stage=stage, error=str(e), traceback=traceback.format_exc()); raise
