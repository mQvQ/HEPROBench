"""A new dataset and a new method can be added without editing the framework code."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("xgboost")

ROOT = Path(__file__).resolve().parents[1]


def _cli(*args: str) -> dict:
    out = subprocess.run([sys.executable, "-m", "heprobench", *args], cwd=ROOT, check=True, capture_output=True, text=True)
    text = out.stdout
    start = text.rfind("\n{") + 1  # the CLI prints its JSON summary last
    return json.loads(text[start:])


def test_toy_dataset_and_method_end_to_end(tmp_path):
    examples = tmp_path / "examples"
    shutil.copytree(ROOT / "examples" / "new_method", examples / "new_method")
    shutil.copytree(ROOT / "examples" / "new_dataset", examples / "new_dataset")
    subprocess.run([sys.executable, str(examples / "new_dataset" / "make_toy_dataset.py")], check=True, capture_output=True)
    config = examples / "new_method" / "experiment.json"
    payload = json.loads(config.read_text())
    payload["output"]["run_dir"] = str(tmp_path / "run")
    config.write_text(json.dumps(payload))

    for split in ("train", "valid", "test"):
        _cli("validate-data", "--config", str(config), "--split", split)
    assert "linear_rgb" not in _cli("list-methods")
    _cli("train", "--config", str(config))
    _cli("infer", "--config", str(config))
    pred = tmp_path / "run" / "predictions"
    _cli("validate-submission", "--config", str(config), "--pred-dir", str(pred / "test"))
    _cli("evaluate", "--config", str(config), "--pred-dir", str(pred), "--no-perceptual")
    cell_dir = pred / "test" / "cell_metrics"
    pcc = json.loads((cell_dir / "cell_pcc_summary.json").read_text())
    classification = json.loads((cell_dir / "cell_classification_summary.json").read_text())
    assert pcc["mean_of_marker_means"] > 0.5
    assert classification["n_markers"] == 2  # DAPI is positive in every cell: one class, not scored
    assert classification["mean_auroc"] > 0.7
