#!/usr/bin/env python3
"""Compare the preprocessing of the CRC-CODEX demo region with the values stored in the bundle.

Run the preprocessing first:

    python -m heprobench preprocess --config configs/crc_codex_demo/preprocessing.json \
        --set dataset.root_dir=<bundle>/raw

then:

    python scripts/verify_crc_codex_demo_preprocessing.py --bundle <bundle> \
        --output outputs/crc_codex_demo/preprocessing

Compared quantities:

* normalized tiles: the produced ``patches/target_norm`` tiles against ``<bundle>/targets`` on the
  channels present in both (the bundle holds the tiles that pass the patch QC);
* patch QC: ``nuclear_std``, ``robust_nmi`` and ``nmi`` against ``raw/reference_patch_qc.csv`` and the
  pass/fail decision of every tile;
* H&E tiles: the produced tiles against ``<bundle>/images`` (file bytes and decoded pixels; the JPEG
  bytes depend on the libvips and libjpeg versions);
* cell means: the produced cell table against ``<bundle>/cell_annotations.csv`` by cell ID, on the
  shared channels (bundle values are stored with 5 significant digits). Cell IDs only correspond
  when the masks were taken from ``<bundle>/masks``.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _tile_key(name: str) -> tuple[int, int]:
    match = re.search(r"_(\d+)_(\d+)\.[A-Za-z]+$", name)
    if match is None:
        raise ValueError(f"Cannot parse tile indices from {name}")
    return int(match.group(1)), int(match.group(2))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/crc_codex_demo/preprocessing"))
    parser.add_argument("--strict", action="store_true", help="Exit with status 1 if normalized tiles or QC decisions differ")
    args = parser.parse_args()
    bundle, out = args.bundle, args.output
    from PIL import Image

    region = json.loads((bundle / "raw" / "reference.json").read_text())["region"]
    produced_channels = json.loads((out / "channel_names.json").read_text())
    bundle_channels = json.loads((bundle / "channel_names.json").read_text())
    shared = [name for name in produced_channels if name in bundle_channels]
    patches = {(int(r["fov_row"]), int(r["fov_col"])): r for r in _read_csv(out / "manifests" / "patch_qc.csv")
               if r["fov_name"] == region}
    report: dict[str, object] = {"region": region, "shared_channels": shared}

    # normalized tiles
    tile_diff, n_tiles, n_values_differ = 0, 0, 0
    for path in sorted((bundle / "targets").glob(f"{region}_patch_*.npy")):
        key = _tile_key(path.name)
        reference = np.load(path).astype(np.int64)
        produced = np.load(out / patches[key]["target_path"]).astype(np.int64)
        a = produced[..., [produced_channels.index(c) for c in shared]]
        b = reference[..., [bundle_channels.index(c) for c in shared]]
        tile_diff = max(tile_diff, int(np.abs(a - b).max()))
        n_values_differ += int((a != b).sum())
        n_tiles += 1
    report["normalized_tiles"] = {"n_tiles": n_tiles, "max_abs_difference": tile_diff, "n_values_different": n_values_differ}

    # patch QC
    reference_qc = {(int(r["fov_row"]), int(r["fov_col"])): r for r in _read_csv(bundle / "raw" / "reference_patch_qc.csv")}
    diffs = {"nuclear_std": [], "robust_nmi": [], "nmi": []}
    decision_mismatch = []
    for key, ref in reference_qc.items():
        row = patches[key]
        for name, values in diffs.items():
            values.append(abs(float(row[name]) - float(ref[name])))
        if int(ref["qc_pass"]) != int(row["qc_pass"]):
            decision_mismatch.append(f"{key[0]:03d}_{key[1]:03d}")
    listed = {_tile_key(path.name) for path in (bundle / "images").glob(f"{region}_patch_*.jpg")}
    passing = {key for key, row in patches.items() if int(row["qc_pass"]) == 1}
    report["patch_qc"] = {
        "n_tiles": len(reference_qc),
        **{f"max_abs_difference_{k}": float(max(v)) if v else None for k, v in diffs.items()},
        "decision_mismatches": decision_mismatch,
        "passing_tiles_equal_bundle_tiles": passing == listed,
    }

    # H&E tiles
    he_max, he_mean, he_bytes_equal = 0, [], 0
    for path in sorted((bundle / "images").glob(f"{region}_patch_*.jpg")):
        produced_path = out / patches[_tile_key(path.name)]["image_path"]
        he_bytes_equal += int(produced_path.read_bytes() == path.read_bytes())
        reference = np.asarray(Image.open(path).convert("RGB")).astype(np.int64)
        produced = np.asarray(Image.open(produced_path).convert("RGB")).astype(np.int64)
        he_max = max(he_max, int(np.abs(produced - reference).max()))
        he_mean.append(float(np.abs(produced - reference).mean()))
    report["he_tiles"] = {"n_tiles": len(he_mean), "n_identical_files": he_bytes_equal, "max_abs_difference": he_max,
                          "mean_abs_difference": float(np.mean(he_mean)) if he_mean else None}

    # cell means
    produced_cells = {int(r["global_cell_id"]): r for r in _read_csv(out / "cell_table.csv") if r["fov_name"] == region}
    reference_cells = [r for r in _read_csv(bundle / "cell_annotations.csv") if r["slide_name"] == region]
    matched = [(produced_cells[int(r["global_cell_id"])], r) for r in reference_cells if int(r["global_cell_id"]) in produced_cells]
    cell_report: dict[str, object] = {"n_reference_cells": len(reference_cells), "n_matched_by_id": len(matched)}
    for channel in shared:
        a = np.asarray([float(p[channel]) for p, _ in matched])
        b = np.asarray([float(r[channel]) for _, r in matched])
        if a.size:
            difference = np.abs(a - b)
            cell_report[channel] = {"max_abs_difference": float(difference.max()),
                                    "n_above_0.01": int((difference > 0.01).sum())}
    report["cell_means"] = cell_report
    print(json.dumps(report, indent=2))
    if args.strict and (tile_diff > 0 or decision_mismatch or passing != listed):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
