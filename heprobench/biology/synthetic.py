"""Small synthetic dataset for testing the biological evaluation end to end."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

MARKERS = ["Cytokeratin", "CD3", "CD20", "CD68", "aSMA", "DAPI"]
TYPES = {  # annotated label -> marker that is high
    "tumor cells": "Cytokeratin",
    "CD4+ T cells": "CD3",
    "CD8+ T cells": "CD3",
    "B cells": "CD20",
    "CD68+ macrophages": "CD68",
    "stroma": "aSMA",
    "dirt": None,
}
CLASSES = {"Tumor": ["tumor cells"], "T": ["CD4+ T cells", "CD8+ T cells"], "B": ["B cells"],
           "Macrophage": ["CD68+ macrophages"], "Stroma": ["stroma"]}
COMPARTMENTS = {"Tumor": ["Tumor"], "Immune": ["T", "B", "Macrophage"], "Stromal": ["Stroma"]}
NEIGHBORHOODS = ["Bulk tumor", "Immune aggregate", "Stroma"]


def make_dataset(root: str | Path, *, seed: int = 0, cells_per_region: int = 500) -> dict[str, Path]:
    """Write reference cells and two methods' predictions/readouts; returns the file paths."""
    rng = np.random.default_rng(seed)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    splits = ["train"] * 6 + ["valid"] * 2 + ["test"] * 4
    rows = []
    for r, split in enumerate(splits):
        region = f"region_{r:02d}"
        group = "TMA_A" if r % 2 == 0 else "TMA_B"
        xy = rng.uniform(0, 400, size=(cells_per_region, 2))
        zone = np.where(xy[:, 0] < 150, 0, np.where(xy[:, 0] < 280, 1, 2))
        probs = {0: [0.75, 0.05, 0.03, 0.05, 0.1, 0.0, 0.02], 1: [0.05, 0.25, 0.15, 0.25, 0.15, 0.13, 0.02],
                 2: [0.05, 0.05, 0.03, 0.12, 0.05, 0.68, 0.02]}
        labels = list(TYPES)
        for i in range(cells_per_region):
            t = labels[rng.choice(len(labels), p=probs[zone[i]])]
            values = {m: float(rng.normal(1.0, 0.6)) for m in MARKERS}
            if TYPES[t]:
                values[TYPES[t]] += 3.0
            values = {m: max(v, 0.0) * (1.3 if group == "TMA_B" else 1.0) for m, v in values.items()}
            rows.append({"slide_name": region, "global_cell_id": i + 1, "split": split, "tma": group,
                         "x": xy[i, 0], "y": xy[i, 1], "cell_type": t, "neighborhood": NEIGHBORHOODS[zone[i]], **values})
    ref = pd.DataFrame(rows)
    for m in MARKERS:
        ref[f"{m}_pos"] = (ref[m] > 2.5).astype(int)
    ref.loc[ref.sample(frac=0.1, random_state=seed).index, "cell_type"] = np.nan  # unmatched cells
    paths = {"reference": root / "cells.csv"}
    ref.to_csv(paths["reference"], index=False)
    test = ref[ref.split == "test"]
    for name, noise in (("good", 0.5), ("poor", 3.0)):
        pred = test[["slide_name", "global_cell_id", "split"]].copy()
        for m in MARKERS:
            pred[f"pred_{m}"] = 0.4 * test[m] + rng.normal(0, noise, len(test))
            pred[f"gt_{m}"] = test[m]
        paths[name] = root / f"{name}_cell_values_test.csv"
        pred.to_csv(paths[name], index=False)
        readout = test[["slide_name", "global_cell_id"]].copy()
        for m in MARKERS:
            readout[f"prob_{m}"] = 1 / (1 + np.exp(-(pred[f"pred_{m}"] - 1.2) * 3))
        paths[f"{name}_readout"] = root / f"{name}_readout.csv"
        readout.to_csv(paths[f"{name}_readout"], index=False)
    return paths


def make_config(paths: dict[str, Path], output_dir: str | Path) -> dict:
    return {
        "schema_version": "heprobench_biology_v1",
        "reference": {"cells": str(paths["reference"])},
        "predictions": {name: {"cells": str(paths[name]), "readout": str(paths[f"{name}_readout"])} for name in ("good", "poor")},
        "cell_types": {
            "markers": ["Cytokeratin", "CD3", "CD20", "CD68", "aSMA"],
            "rank_groups": ["split", "tma"],
            "classes": CLASSES,
            "excluded": ["dirt"],
            "compartments": COMPARTMENTS,
            "subtype_compartments": ["Immune"],
            "min_region_cells": 100,
            "bootstrap": 50,
            "permutations": 2,
            "classifier": {"n_estimators": 200, "n_jobs": 2},
        },
        "neighborhoods": {"kept": NEIGHBORHOODS, "k": 10},
        "enrichment": {"k": 10, "permutations": 50},
        "spatial": {"markers": ["Cytokeratin", "CD3", "CD20", "CD68"], "pixel_size_um": 0.5, "niche_k": 8},
        "scale": {"levels": [1, 4, 16]},
        "output_dir": str(output_dir),
    }
