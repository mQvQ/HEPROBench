"""Precompute HEX regression targets for the train and valid splits.

For every row of the split CSV the target is the per-channel mean of the
central 14x14 pixels of the registered marker array (``target_path``), which is
what ``hex.utils.CustomDataset`` computes on the fly. The values are written to
``<out_dir>/{train,valid}.npy`` (float64, one row per CSV row) together with a
``manifest.json`` that records the CSV sha256. Training reads the cache when
``HEX_LABEL_CACHE=<out_dir>`` is set. The first, middle and last row of each
split are recomputed from the full array and compared exactly.

Usage:
  python cache_labels.py --dataroot /path/to/cohort --panel_key default --out_dir /path/to/labels/<cohort>
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


def split_csv(dataroot: Path, phase: str, panel_key: str, explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    suffix = "_" + panel_key if panel_key in ["panel-1", "panel-2"] else ""
    return dataroot / (phase + "_filter_dapi_std_11_inv_red_nmi_003_patch_meta" + suffix + ".csv")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataroot", required=True)
    p.add_argument("--panel_key", default="default")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--train_csv", default=None)
    p.add_argument("--val_csv", default=None)
    args = p.parse_args()

    dest = Path(args.out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for phase, explicit in (("train", args.train_csv), ("valid", args.val_csv)):
        csv = split_csv(Path(args.dataroot), phase, args.panel_key, explicit)
        df = pd.read_csv(csv)
        assert len(df) > 0
        data_root = Path(args.dataroot)
        if args.panel_key in ["panel-1", "panel-2"]:
            data_root = data_root / "Series-14-After-Registration-High-Quality-Region-Cropped-Patch"
        checks = set([0, len(df) // 2, len(df) - 1])
        checked = []
        arr = None
        t = time.monotonic()
        for i, rel in enumerate(df.target_path):
            path = data_root / rel
            a = np.load(path, mmap_mode="r", allow_pickle=False)
            assert a.ndim == 3 and min(a.shape[:2]) >= 14
            x, y = a.shape[0] // 2, a.shape[1] // 2
            v = np.mean(a[x - 7:x + 7, y - 7:y + 7, :], axis=(0, 1))
            assert np.isfinite(v).all()
            if arr is None:
                arr = np.lib.format.open_memmap(dest / (phase + ".tmp.npy"), mode="w+", dtype=np.float64, shape=(len(df), len(v)))
            arr[i] = v
            if i in checks:
                full = np.load(path, allow_pickle=False)
                ref = np.mean(full[x - 7:x + 7, y - 7:y + 7, :], axis=(0, 1))
                assert np.array_equal(ref, arr[i]), "Cached target differs"
                checked.append(i)
            if (i + 1) % 1000 == 0:
                (dest / "progress.json").write_text(json.dumps({"phase": phase, "rows": i + 1, "total": len(df), "elapsed": time.monotonic() - t}))
                print(phase, i + 1, len(df), flush=True)
            del a
        arr.flush()
        channels = arr.shape[1]
        del arr
        (dest / (phase + ".tmp.npy")).replace(dest / (phase + ".npy"))
        manifest[phase] = {
            "rows": len(df),
            "channels": channels,
            "csv_path": str(csv),
            "csv_sha256": hashlib.sha256(csv.read_bytes()).hexdigest(),
            "exact_full_load_checks": checked,
            "seconds": time.monotonic() - t,
            "label_scale_in_cache": 1.0,
        }
        assert len(checked) == len(checks)
    (dest / "manifest.tmp").write_text(json.dumps(manifest, indent=2))
    (dest / "manifest.tmp").replace(dest / "manifest.json")
    print("CACHE_COMPLETE", json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
