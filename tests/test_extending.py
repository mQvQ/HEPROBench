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


def test_scaffolded_method_passes_the_method_check(tmp_path):
    toy = tmp_path / "toy"
    subprocess.run([sys.executable, str(ROOT / "examples" / "new_dataset" / "make_toy_dataset.py"), "--output", str(toy)],
                   check=True, capture_output=True)
    config = tmp_path / "configs" / "toy_method.json"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "scaffold_method.py"), "toy_method",
                    "--dest", str(tmp_path / "toy_method"), "--config", str(config), "--data-root", str(toy),
                    "--run-dir", str(tmp_path / "run"), "--device", "cpu"], cwd=ROOT, check=True, capture_output=True)
    registry = json.loads((tmp_path / "toy_method" / "registry.json").read_text())
    assert list(registry["methods"]) == ["toy_method"]
    duplicate = subprocess.run([sys.executable, str(ROOT / "scripts" / "scaffold_method.py"), "rosie",
                                "--dest", str(tmp_path / "rosie"), "--config", str(tmp_path / "rosie.json"),
                                "--data-root", str(toy)], cwd=ROOT, capture_output=True, text=True)
    assert duplicate.returncode != 0 and "already registered" in duplicate.stderr

    check = subprocess.run([sys.executable, str(ROOT / "scripts" / "check_method.py"), "--config", str(config)],
                           cwd=ROOT, capture_output=True, text=True)
    assert check.returncode == 0, check.stdout[-2000:]
    summary = json.loads((tmp_path / "run" / "check_method.json").read_text())
    assert summary["status"] == "passed"
    assert {step["step"] for step in summary["steps"]} >= {"train", "infer_valid", "infer_test",
                                                           "validate_submission_test", "evaluate"}
    assert summary["cell_pcc_mean"] > 0.5
