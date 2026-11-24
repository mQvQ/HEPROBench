#!/usr/bin/env python3
"""Pick the checkpoint with the highest validation slide-macro pixel PCC.

Reads one or more cg_valcurve.py outputs (e.g. one per training seed) and prints
"<ckpt_dir> <iter> <pcc>" for the best finite iter_<N> checkpoint; ``latest`` is not a candidate.
Only validation data enter this choice.
usage: python selection/select_checkpoint.py VALCURVE_JSON [VALCURVE_JSON ...]
"""
import json
import sys

best = None
for path in sys.argv[1:]:
    curve = json.load(open(path))
    for r in curve['results']:
        v = r.get('slide_macro_pixel_pcc')
        if v is not None and r['iter'] < 10 ** 9 and (best is None or v > best[0]):
            best = (v, curve['ckpt_dir'], r['iter'])
if best is None:
    raise SystemExit('no finite checkpoint with a validation PCC')
print(best[1], best[2], round(best[0], 4))
