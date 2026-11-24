"""A new dataset and a new method can be added without editing the framework code."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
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
    scaffold = subprocess.run([sys.executable, str(ROOT / "scripts" / "scaffold_method.py"), "toy_method",
                               "--dest", str(tmp_path / "toy_method"), "--config", str(config), "--data-root", str(toy),
                               "--run-dir", str(tmp_path / "run"), "--device", "cpu"],
                              cwd=ROOT, check=True, capture_output=True, text=True)
    assert scaffold.stdout.strip().splitlines()[-1].endswith(f"--config {config} --device cpu")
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
    last = check.stdout.strip().splitlines()[-3:]
    assert last[0].startswith("Test cell PCC") and last[1].startswith("Test cell classification AUROC")
    assert last[2].startswith("Method check passed")


def _h5(path: Path, mtime: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    os.utime(path, (mtime, mtime))


def test_method_check_does_not_score_predictions_of_an_earlier_run(tmp_path):
    """The template writes predictions/{valid,test}; a real runner may write predictions/<name>/{valid,test}."""
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        from check_method import _prediction_root
    finally:
        sys.path.pop(0)
    now = time.time()
    for split in ("valid", "test"):
        _h5(tmp_path / "predictions" / split / "slide.h5", now - 3600)
    assert _prediction_root(tmp_path, since=now - 1) is None
    for split in ("valid", "test"):
        _h5(tmp_path / "predictions" / "MyMethod" / split / "slide.h5", now)
    assert _prediction_root(tmp_path) == tmp_path / "predictions"  # without a start time: the old files
    assert _prediction_root(tmp_path, since=now - 1) == tmp_path / "predictions" / "MyMethod"


def test_cli_train_runner_example_dry_run(tmp_path):
    """The add-method skill's example runner (own training CLI, in-process inference) prints its command."""
    config = tmp_path / "experiment.json"
    config.write_text(json.dumps({
        "extends": [str(ROOT / "configs" / "experiments" / "rosie.json")],
        "data": {
            "root_dir": str(ROOT / "demo_data"),
            "csv_path": str(ROOT / "demo_data" / "splits" / "{split}.csv"),
            "train_csv": str(ROOT / "demo_data" / "splits" / "train.csv"),
            "channel_names_file": str(ROOT / "demo_data" / "channel_names.json"),
            "targ_channel_names": json.loads((ROOT / "demo_data" / "channel_names.json").read_text()),
        },
        "train": {"epochs": 3, "learning_rate": 0.001},
        "output": {"run_dir": str(tmp_path / "run")},
    }))
    runner = ROOT / ".claude" / "skills" / "add-method" / "cli_train_runner.py"
    out = subprocess.run([sys.executable, str(runner), "train", "--config", str(config), "--dry-run"],
                         cwd=ROOT, check=True, capture_output=True, text=True)
    command = json.loads(out.stdout)["command"]
    assert command[command.index("--csv") + 1] == str(tmp_path / "run" / "train_data" / "train.csv")
    assert command[command.index("--epochs") + 1] == "3" and command[command.index("--lr") + 1] == "0.001"
    assert not (tmp_path / "run").exists()
