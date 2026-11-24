#!/usr/bin/env python3
"""HEPROBench runner for a PyTorch method that is called in-process.

Reference for the add-method skill. Copy it to methods/<name>/runner.py and
edit the parts marked ADAPT; everything else is the HEPROBench contract
(docs/add_method.md) and normally stays as it is:

    runner.py train --config <run_dir>/resolved_config.train.json [--dry-run]
    runner.py infer --config <run_dir>/resolved_config.infer.json [--dry-run]

Inputs: H&E patches (RGB, uint8) and target arrays (.npy, [H, W, C], uint8,
channels in the order of the dataset's channel_names.json), listed per split
in the dataset's split CSVs. Output of infer: one HDF5 file per slide and split,
uint8 predictions [N, H, W, C] in the same intensity scale and channel order.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from heprobench.config import load_dataset_config
from heprobench.experiment import load_experiment_config
from heprobench.io_h5 import write_slide_h5
from heprobench.schema import group_by_slide, load_channel_names, load_records

METHOD = "my_method"  # ADAPT: the name in the registry and in method.name of the configuration
HERE = Path(__file__).resolve().parent
IMPLEMENTATION = HERE / "implementation"  # the method's own code, kept unchanged


# ----------------------------------------------------------------- HEPROBench contract


def _source(config_path: Path) -> Path:
    """The user's experiment file; relative paths in the resolved config refer to it."""
    config, _ = load_experiment_config(config_path)
    return Path(config.get("_heprobench", {}).get("source_config", config_path))


def _records(config_path: Path, split: str):
    cfg, _ = load_dataset_config(_source(config_path), split_override=split)
    dataset = cfg["dataset"]
    return load_records(dataset), load_channel_names(dataset["channel_names"])


def _resolve(config_path: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (_source(config_path).parent / path).resolve()


def _run_dir(config: dict, config_path: Path) -> Path:
    return _resolve(config_path, config["output"]["run_dir"])


def _device(config: dict):
    import torch

    requested = str(config.get("runtime", {}).get("device") or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print(f"{requested} requested but CUDA is not available; using cpu", file=sys.stderr)
        requested = "cpu"
    return torch.device(requested)


def _checkpoint(config: dict, config_path: Path) -> Path:
    model = config.get("model", {})
    if model.get("checkpoint_path"):
        return _resolve(config_path, model["checkpoint_path"])
    return _run_dir(config, config_path) / "checkpoint" / "model.pt"


def _load_pair(record) -> tuple[np.ndarray, np.ndarray]:
    from PIL import Image

    he = np.asarray(Image.open(record.image_path).convert("RGB"), dtype=np.uint8)
    target = np.load(record.target_path)
    return he, target


# ----------------------------------------------------------------- method (ADAPT)


def build_model(n_channels: int, settings: dict):
    """ADAPT: construct the method's model, e.g. `from implementation.model import Net; return Net(n_channels)`."""
    sys.path.insert(0, str(IMPLEMENTATION))
    raise NotImplementedError("build_model: import and construct the method's model")


def to_input(he: np.ndarray):
    """ADAPT: H&E uint8 [H, W, 3] -> model input tensor [3, H, W], with the method's own normalization."""
    raise NotImplementedError


def to_target(target: np.ndarray):
    """ADAPT: target uint8 [H, W, C] -> training target tensor [C, H, W] in the method's own scale (e.g. / 255)."""
    raise NotImplementedError


def to_uint8(output) -> np.ndarray:
    """ADAPT: model output [C, H, W] for one patch -> uint8 [H, W, C] on the 0-255 target scale (inverse of to_target)."""
    raise NotImplementedError


def train(config_path: Path) -> dict:
    config, _ = load_experiment_config(config_path)
    settings = {**config.get("train", {}), **config.get(METHOD, {})}
    records, channels = _records(config_path, "train")
    valid_records, _ = _records(config_path, "valid")
    device = _device(config)
    model = build_model(len(channels), settings).to(device)
    # ADAPT: run the method's own training loop on `records` (and `valid_records` for model selection),
    # with batch size, number of steps or epochs, learning rate, seed and num_workers from `settings`.
    # Wrap the records in a torch Dataset that returns (to_input(he), to_target(target)) per record.
    raise NotImplementedError("train: call the method's training loop")
    checkpoint = _checkpoint(config, config_path)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    # ADAPT: save in the method's own format, e.g. torch.save({"state_dict": model.state_dict()}, checkpoint)
    return {"task": "train", "checkpoint": str(checkpoint), "n_patches": len(records), "channels": channels}


def infer(config_path: Path) -> dict:
    import torch

    config, _ = load_experiment_config(config_path)
    settings = {**config.get("inference", {}), **config.get(METHOD, {})}
    device = _device(config)
    _, channels = _records(config_path, "train")
    model = build_model(len(channels), settings)
    # ADAPT: load the checkpoint written by train(), in the method's own format.
    model.load_state_dict(torch.load(_checkpoint(config, config_path), map_location="cpu")["state_dict"])
    model.to(device).eval()
    inference = config.get("inference", {})
    # `heprobench infer --split <name>` sets inference.split; otherwise both splits are written.
    splits = [inference["split"]] if inference.get("split") else inference.get("splits", ["valid", "test"])
    run_dir = _run_dir(config, config_path)
    written = {}
    for split in splits:
        records, split_channels = _records(config_path, split)
        if split_channels != channels:
            raise ValueError("Channel names differ between training and inference")
        for slide, slide_records in group_by_slide(records).items():
            preds = []
            with torch.no_grad():
                for record in slide_records:  # the order of the records is the order in the HDF5 file
                    he, _ = _load_pair(record)
                    output = model(to_input(he).unsqueeze(0).to(device))[0]
                    preds.append(to_uint8(output.float().cpu()))
            write_slide_h5(run_dir / "predictions" / split / f"{slide}.h5", np.stack(preds), slide_records, channels,
                           {"method": METHOD, "split": split})
        written[split] = str(run_dir / "predictions" / split)
    return {"task": "infer", "predictions": written}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["train", "infer"])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        print(json.dumps({"method": METHOD, "task": args.task, "config": str(args.config)}))
        return 0
    print(json.dumps(train(args.config) if args.task == "train" else infer(args.config)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
