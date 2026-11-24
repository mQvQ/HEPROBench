#!/usr/bin/env python3
"""Template method: per-channel linear regression from H&E RGB values.

The HEPROBench CLI calls ``runner.py train --config <resolved.json>`` and
``runner.py infer --config <resolved.json>``. A real method replaces the body of
``train`` and ``infer`` with calls into its own implementation; the contract is
only the configuration it reads and the HDF5 predictions it writes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from heprobench.config import load_dataset_config
from heprobench.experiment import load_experiment_config
from heprobench.io_h5 import write_slide_h5
from heprobench.schema import group_by_slide, load_channel_names, load_records


def _source(config_path: Path) -> Path:
    """The user's experiment file; relative paths in the resolved config refer to it."""
    config, _ = load_experiment_config(config_path)
    return Path(config.get("_heprobench", {}).get("source_config", config_path))


def _records(config_path: Path, split: str):
    cfg, _ = load_dataset_config(_source(config_path), split_override=split)
    dataset = cfg["dataset"]
    return load_records(dataset), load_channel_names(dataset["channel_names"])


def _run_dir(config: dict, config_path: Path) -> Path:
    run_dir = Path(config["output"]["run_dir"])
    return run_dir if run_dir.is_absolute() else (_source(config_path).parent / run_dir).resolve()


def train(config_path: Path) -> dict:
    config, _ = load_experiment_config(config_path)
    records, channels = _records(config_path, "train")
    rng = np.random.default_rng(int(config.get("train", {}).get("seed", 0)))
    xs, ys = [], []
    for record in records:
        rgb = np.asarray(Image.open(record.image_path).convert("RGB"), dtype=np.float64).reshape(-1, 3) / 255.0
        target = np.load(record.target_path).astype(np.float64).reshape(-1, len(channels))
        pick = rng.choice(len(rgb), size=min(4096, len(rgb)), replace=False)
        xs.append(np.c_[rgb[pick], np.ones(len(pick))])
        ys.append(target[pick])
    coefficients, *_ = np.linalg.lstsq(np.vstack(xs), np.vstack(ys), rcond=None)
    run_dir = _run_dir(config, config_path)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "model.json").write_text(json.dumps({"channels": channels, "coefficients": coefficients.tolist()}))
    return {"task": "train", "model": str(run_dir / "model.json"), "n_patches": len(records)}


def infer(config_path: Path) -> dict:
    config, _ = load_experiment_config(config_path)
    run_dir = _run_dir(config, config_path)
    model = json.loads((run_dir / "model.json").read_text())
    coefficients = np.asarray(model["coefficients"])
    inference = config.get("inference", {})
    # `heprobench infer --split <name>` sets inference.split; otherwise all listed splits are written.
    splits = [inference["split"]] if inference.get("split") else inference.get("splits", ["valid", "test"])
    written = {}
    for split in splits:
        records, channels = _records(config_path, split)
        if channels != model["channels"]:
            raise ValueError("Channel names differ between training and inference")
        for slide, slide_records in group_by_slide(records).items():
            preds = []
            for record in slide_records:
                rgb = np.asarray(Image.open(record.image_path).convert("RGB"), dtype=np.float64) / 255.0
                h, w, _ = rgb.shape
                x = np.c_[rgb.reshape(-1, 3), np.ones(h * w)]
                preds.append(np.clip(x @ coefficients, 0, 255).reshape(h, w, -1).astype(np.uint8))
            write_slide_h5(run_dir / "predictions" / split / f"{slide}.h5", np.stack(preds), slide_records, channels,
                           {"method": "linear_rgb", "split": split})
        written[split] = str(run_dir / "predictions" / split)
    return {"task": "infer", "predictions": written}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["train", "infer"])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        print(json.dumps({"task": args.task, "config": str(args.config)}))
        return 0
    print(json.dumps(train(args.config) if args.task == "train" else infer(args.config)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
