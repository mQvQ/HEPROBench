#!/usr/bin/env python3
"""HEPROBench runner: the method's own training CLI through an adapter CSV, inference in-process.

Reference for the add-method skill, for a method whose training script builds
its own data loader from a CSV (so it cannot take a torch Dataset) and whose
model and predict function can be imported. Copy it to methods/<name>/runner.py
and edit the parts marked ADAPT. The training script runs unchanged as a
subprocess; only the CSV it reads is written by the runner.

    runner.py train --config <run_dir>/resolved_config.train.json [--dry-run]
    runner.py infer --config <run_dir>/resolved_config.infer.json [--dry-run]
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from heprobench.config import load_dataset_config
from heprobench.experiment import load_experiment_config
from heprobench.io_h5 import write_slide_h5
from heprobench.schema import group_by_slide, load_channel_names, load_records

METHOD = "my_method"  # ADAPT: the name in the registry and in method.name of the configuration
IMPLEMENTATION = Path(__file__).resolve().parent / "implementation"  # the method's own code, unchanged


def _source(config: dict, config_path: Path) -> Path:
    return Path(config.get("_heprobench", {}).get("source_config", config_path))


def _records(config: dict, config_path: Path, split: str):
    cfg, _ = load_dataset_config(_source(config, config_path), split_override=split)
    return load_records(cfg["dataset"]), load_channel_names(cfg["dataset"]["channel_names"])


def _path(config: dict, config_path: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (_source(config, config_path).parent / path).resolve()


def _checkpoint(config: dict, config_path: Path, run_dir: Path) -> Path:
    value = config.get("model", {}).get("checkpoint_path")
    return _path(config, config_path, value) if value else run_dir / "train" / "best.pt"  # ADAPT: file the CLI writes


# ----------------------------------------------------------------- method (ADAPT)


def write_adapter_csv(records, path: Path) -> None:
    """ADAPT: one row per patch in the format the training script reads (here columns he, markers).
    Record paths are absolute."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["he", "markers"])
        for record in records:
            writer.writerow([record.image_path, record.target_path])


def train_command(config: dict, train_csv: Path, valid_csv: Path, out_dir: Path) -> list[str]:
    """ADAPT: the training command line of the method, settings from `train` and the method's own section."""
    settings = {**config.get("train", {}), **config.get(METHOD, {})}
    command = [sys.executable, str(IMPLEMENTATION / "train.py"), "train",
               "--csv", str(train_csv), "--val-csv", str(valid_csv),
               "--channels", str(len(config["data"]["targ_channel_names"])), "--out", str(out_dir)]
    flags = {"epochs": "--epochs", "batch_size": "--batch-size", "learning_rate": "--lr",
             "num_workers": "--workers", "seed": "--seed"}
    for key, flag in flags.items():
        if settings.get(key) is not None:
            command += [flag, str(settings[key])]
    return command


def load_model(checkpoint: Path, device: str):
    """ADAPT: e.g. sys.path.insert(0, str(IMPLEMENTATION)); from train import load_model; return load_model(checkpoint, device)."""
    raise NotImplementedError


def predict(model, he: np.ndarray, device: str) -> np.ndarray:
    """ADAPT: H&E uint8 [H, W, 3] -> uint8 [H, W, C] on the 0-255 target scale.
    If the method's own predict already returns this, call it; no further conversion is needed."""
    raise NotImplementedError


# ----------------------------------------------------------------- HEPROBench contract


def train(config: dict, config_path: Path, run_dir: Path, dry_run: bool) -> dict:
    data_dir = run_dir / "train_data"
    command = train_command(config, data_dir / "train.csv", data_dir / "valid.csv", run_dir / "train")
    if dry_run:
        return {"task": "train", "command": command}
    for split, name in (("train", "train.csv"), ("valid", "valid.csv")):  # never the test split
        write_adapter_csv(_records(config, config_path, split)[0], data_dir / name)
    subprocess.run(command, cwd=IMPLEMENTATION, check=True)
    return {"task": "train", "command": command, "checkpoint": str(_checkpoint(config, config_path, run_dir))}


def infer(config: dict, config_path: Path, run_dir: Path, dry_run: bool) -> dict:
    inference = config.get("inference", {})
    splits = [inference["split"]] if inference.get("split") else inference.get("splits", ["valid", "test"])
    checkpoint = _checkpoint(config, config_path, run_dir)
    if dry_run:
        return {"task": "infer", "checkpoint": str(checkpoint), "splits": splits}
    from PIL import Image

    device = str(config.get("runtime", {}).get("device") or "cpu")
    model = load_model(checkpoint, device)
    written = {}
    for split in splits:
        records, channels = _records(config, config_path, split)
        for slide, slide_records in group_by_slide(records).items():  # record order = order in the HDF5 file
            preds = [predict(model, np.asarray(Image.open(r.image_path).convert("RGB")), device) for r in slide_records]
            write_slide_h5(run_dir / "predictions" / split / f"{slide}.h5", np.stack(preds).astype(np.uint8),
                           slide_records, channels, {"method": METHOD, "split": split})
        written[split] = str(run_dir / "predictions" / split)
    return {"task": "infer", "predictions": written}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["train", "infer"])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config, _ = load_experiment_config(args.config)
    run_dir = _path(config, args.config, config["output"]["run_dir"])
    task = train if args.task == "train" else infer
    print(json.dumps(task(config, args.config, run_dir, args.dry_run)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
