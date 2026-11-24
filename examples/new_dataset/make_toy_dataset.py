#!/usr/bin/env python3
"""Write a small synthetic dataset in the HEPROBench data format.

The layout is the one described in docs/add_dataset.md: patch images, target
arrays, cell-ID masks, split CSVs, the channel list and a cell table with
measured cell-mean intensities and binary labels. Use it as a template for
converting a new cohort.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

CHANNELS = ["DAPI", "CD3", "PanCK"]


def _blobs(rng, size, n):
    """Integer cell mask with ``n`` disc-shaped cells."""
    mask = np.zeros((size, size), np.int32)
    yy, xx = np.mgrid[:size, :size]
    for cell in range(1, n + 1):
        cy, cx = rng.integers(6, size - 6, 2)
        mask[(yy - cy) ** 2 + (xx - cx) ** 2 <= rng.integers(9, 25)] = cell
    return mask


def make(root: Path, *, patch: int = 128, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    for sub in ("images", "targets", "masks", "splits"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    slides = {"train": ["toy_slide_1", "toy_slide_2"], "valid": ["toy_slide_3"], "test": ["toy_slide_4"]}
    rows, cells = {s: [] for s in slides}, []
    for split, names in slides.items():
        for slide in names:
            next_id = 1
            for r in range(2):
                for c in range(2):
                    mask = _blobs(rng, patch, 40)
                    mask[mask > 0] += next_id - 1
                    ids = np.unique(mask[mask > 0])
                    next_id = int(ids.max()) + 1
                    kind = {i: rng.choice(["tumor", "t_cell", "other"], p=[0.4, 0.3, 0.3]) for i in ids}
                    target = np.zeros((patch, patch, len(CHANNELS)), np.float32)
                    rgb = np.full((patch, patch, 3), (235, 215, 230), np.float32)
                    for i in ids:
                        m = mask == i
                        target[m, 0] = 180
                        target[m, 1] = 200 if kind[i] == "t_cell" else 20
                        target[m, 2] = 220 if kind[i] == "tumor" else 15
                        rgb[m] = (120, 60, 150) if kind[i] != "tumor" else (170, 90, 160)
                    target = np.clip(target + rng.normal(0, 10, target.shape), 0, 255).astype(np.uint8)
                    rgb = np.clip(rgb + rng.normal(0, 8, rgb.shape), 0, 255).astype(np.uint8)
                    stem = f"{slide}_patch_{r}_{c}"
                    Image.fromarray(rgb).save(root / "images" / f"{stem}.png")
                    np.save(root / "targets" / f"{stem}.npy", target)
                    np.save(root / "masks" / f"{stem}.npy", mask)
                    rows[split].append({"slide_name": slide, "row": r, "col": c, "split": split,
                                        "image_path": f"images/{stem}.png", "target_path": f"targets/{stem}.npy",
                                        "mask_path": f"masks/{stem}.npy"})
                    for i in ids:
                        m = mask == i
                        yx = np.argwhere(m).mean(0)
                        values = target[m].astype(float).mean(0)
                        cells.append({"slide_name": slide, "global_cell_id": int(i), "split": split,
                                      "x": c * patch + yx[1], "y": r * patch + yx[0], "cell_type": kind[i],
                                      **{ch: v for ch, v in zip(CHANNELS, values)},
                                      **{f"{ch}_pos": int(v > 100) for ch, v in zip(CHANNELS, values)}})
    fields = ["slide_name", "row", "col", "split", "image_path", "target_path", "mask_path"]
    for split, split_rows in rows.items():
        with open(root / "splits" / f"{split}.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(split_rows)
    (root / "channel_names.json").write_text(json.dumps(CHANNELS))
    with open(root / "cell_annotations.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cells[0]))
        writer.writeheader()
        writer.writerows(cells)
    return root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "toy")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(make(args.output, seed=args.seed))


if __name__ == "__main__":
    main()
