#!/usr/bin/env python3
"""Check that a method meets the HEPROBench contract on one dataset.

Runs, for one experiment configuration and through the unified CLI:
dry runs of train and infer, validate-data on every split, train,
infer on the validation and test splits, validate-submission of both
prediction directories, and evaluate (image and cell-level metrics). Every
step is recorded in a JSON summary; the exit code is 0 only if all steps pass.

Example:
    python scripts/check_method.py --config configs/crc_codex_demo/my_unet.json --device cuda:0
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from heprobench.experiment import get_run_dir, load_experiment_config  # noqa: E402

SPLITS = ("valid", "test")
EVALUATION_FILES = (
    "summary.json",
    "metrics_tile_channel.csv",
    "metrics_slide.csv",
    "cell_metrics/cell_pcc_summary.json",
    "cell_metrics/cell_classification_summary.json",
)


def _run(step: str, args: list[str], log_dir: Path) -> dict[str, Any]:
    command = [sys.executable, "-m", "heprobench", *args]
    log_path = log_dir / f"{step}.log"
    print(f"[{step}] {' '.join(command)}", flush=True)
    started = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
    result = {
        "step": step,
        "status": "passed" if completed.returncode == 0 else "failed",
        "returncode": completed.returncode,
        "seconds": round(time.monotonic() - started, 1),
        "log": str(log_path),
    }
    if completed.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
        print("\n".join(f"    {line}" for line in tail), flush=True)
    return result


def _written_since(directory: Path, since: float | None) -> bool:
    files = list(directory.glob("*.h5"))
    return since is None or (bool(files) and all(path.stat().st_mtime >= since for path in files))


def _prediction_root(run_dir: Path, since: float | None = None) -> Path | None:
    """The one directory under `<run_dir>/predictions` (or itself) with valid/ and test/.

    With `since`, only directories whose HDF5 files were all written after that
    time count, so that predictions left by an earlier run are not scored.
    """
    base = run_dir / "predictions"
    candidates = [base, *sorted(path for path in base.glob("*") if path.is_dir())]
    candidates = [path for path in candidates
                  if all((path / split).is_dir() and _written_since(path / split, since) for split in SPLITS)]
    if candidates and candidates[0] == base and since is None:
        return base
    return candidates[0] if len(candidates) == 1 else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path, help="Experiment configuration of the method")
    parser.add_argument("--device", default=None, help="Override runtime.device, e.g. cuda:0 or cpu")
    parser.add_argument("--skip-train", action="store_true", help="Reuse the existing checkpoint")
    parser.add_argument("--skip-infer", action="store_true", help="Reuse the existing predictions")
    parser.add_argument("--dry-run-only", action="store_true", help="Stop after the dry runs and validate-data")
    parser.add_argument("--summary", type=Path, default=None, help="Default: <run_dir>/check_method.json")
    args = parser.parse_args()

    config_path = args.config.expanduser().resolve()
    config, source = load_experiment_config(config_path)
    method = config.get("method", {})
    method_name = method.get("name") if isinstance(method, dict) else method
    run_dir = get_run_dir(config, method=str(method_name), task="train", source_path=source)
    log_dir = run_dir / "check_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    device = ["--device", args.device] if args.device else []
    cfg = ["--config", str(config_path)]

    steps: list[dict[str, Any]] = []

    def run(step: str, cli_args: list[str]) -> bool:
        steps.append(_run(step, cli_args, log_dir))
        return steps[-1]["status"] == "passed"

    ok = run("dry_run_train", ["train", *cfg, *device, "--dry-run"])
    ok = ok and run("dry_run_infer", ["infer", *cfg, *device, "--dry-run"])
    for split in ("train", *SPLITS):
        ok = ok and run(f"validate_data_{split}", ["validate-data", *cfg, "--split", split])
    if ok and not args.dry_run_only:
        if not args.skip_train:
            ok = run("train", ["train", *cfg, *device])
        since = None if args.skip_infer else time.time() - 1
        if ok and not args.skip_infer:
            for split in SPLITS:
                ok = ok and run(f"infer_{split}", ["infer", *cfg, *device, "--split", split])
        prediction_root = _prediction_root(run_dir, since) if ok else None
        if ok and prediction_root is None:
            written = "written by this infer " if since is not None else ""
            steps.append({"step": "find_predictions", "status": "failed",
                          "detail": f"no single directory with {' and '.join(SPLITS)} {written}"
                                    f"under {run_dir / 'predictions'}"})
            ok = False
        if ok:
            for split in SPLITS:
                ok = ok and run(f"validate_submission_{split}", [
                    "validate-submission", *cfg, "--pred-dir", str(prediction_root / split), "--split", split])
            ok = ok and run("evaluate", ["evaluate", *cfg, "--pred-dir", str(prediction_root), "--no-perceptual"])
        if ok:
            missing = [name for name in EVALUATION_FILES if not (prediction_root / "test" / name).is_file()]
            steps.append({"step": "evaluation_files", "status": "passed" if not missing else "failed", "missing": missing})
            ok = not missing

    summary: dict[str, Any] = {
        "schema": "heprobench_method_check_v1",
        "config": str(config_path),
        "method": method_name,
        "run_dir": str(run_dir),
        "status": "passed" if ok else "failed",
        "steps": steps,
    }
    if ok and not args.dry_run_only:
        test_dir = prediction_root / "test"
        pcc = json.loads((test_dir / "cell_metrics" / "cell_pcc_summary.json").read_text(encoding="utf-8"))
        classification = json.loads((test_dir / "cell_metrics" / "cell_classification_summary.json").read_text(encoding="utf-8"))
        summary["predictions"] = str(test_dir.parent)
        summary["cell_pcc_mean"] = pcc.get("mean_of_marker_means")
        summary["cell_classification_mean_auroc"] = classification.get("mean_auroc")
    summary_path = (args.summary or run_dir / "check_method.json").expanduser().resolve()
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    for step in steps:
        print(f"{step['status']:>7}  {step['step']}")
        if step["status"] == "failed" and step.get("detail"):
            print(f"         {step['detail']}")
    if "cell_pcc_mean" in summary:
        print(f"Predictions: {summary['predictions']}")
        for label, key in (("Test cell PCC (mean over markers)", "cell_pcc_mean"),
                           ("Test cell classification AUROC (mean over markers)", "cell_classification_mean_auroc")):
            value = summary[key]
            print(f"{label}: {value:.4f}" if isinstance(value, (int, float)) else f"{label}: {value}")
    print(f"Method check {summary['status']}: {method_name} ({summary_path})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
