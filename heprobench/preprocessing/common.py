"""Shared helpers of the preprocessing stages: configuration, file IO and stage reports."""
from __future__ import annotations

import csv
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from ..experiment import load_experiment_config, parse_overrides, set_dotted

SCHEMA_VERSION = "heprobench_preprocessing_v1"
STAGES = (
    "split",
    "register",
    "registration-qc",
    "tile",
    "normalize",
    "patch-qc",
    "segment",
    "cell-extract",
    "gate",
)

_SAFE_ID = re.compile(r"^[A-Za-z0-9_.\[\],+-]+$")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: Iterable[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fields: list[str] = []
        for row in rows:
            fields.extend(key for key in row if key not in fields)
    else:
        fields = list(fieldnames)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in fields} for row in rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve(value: str | Path, base: Path) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def require_file(path: Path, description: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"{description} is missing: {path}")
    return path


def relative(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())


def safe_id(value: Any, description: str) -> str:
    identifier = str(value).strip()
    if not identifier or not _SAFE_ID.fullmatch(identifier) or identifier in {".", ".."}:
        raise ValueError(
            f"{description} must be a non-empty filesystem-safe identifier "
            "using letters, numbers, '_', '-', '.', '[', ']', ',', or '+': "
            f"{identifier!r}"
        )
    return identifier


def as_nonnegative_int(value: Any, description: str) -> int:
    text = str(value).strip()
    number = 0 if text == "" else int(float(text))
    if number < 0:
        raise ValueError(f"{description} must be non-negative, received {number}")
    return number


def canonical_identifiers(ctx: dict[str, Any], row: dict[str, str]) -> tuple[str, str, str]:
    columns = ctx["config"]["dataset"].get("columns", {})
    slide_col = str(columns.get("slide_id", "slide_id"))
    sample_col = str(columns.get("sample_id", slide_col))
    fov_col = str(columns.get("fov_id", sample_col))
    sample_col = sample_col if sample_col in row else slide_col
    fov_col = fov_col if fov_col in row else sample_col
    sample_id = safe_id(row.get(sample_col, ""), "sample_id")
    slide_name = safe_id(row.get(slide_col, ""), "slide_id")
    fov_name = safe_id(row.get(fov_col, ""), "fov_id")
    return sample_id, slide_name, fov_name


def stage_report(
    ctx: dict[str, Any], stage: str, *, inputs: list[Path], outputs: list[Path], details: dict[str, Any]
) -> dict[str, Any]:
    report = {
        "schema": "heprobench_preprocessing_stage_v1",
        "dataset": ctx["config"]["dataset"]["name"],
        "stage": stage,
        "created_at": utc_now(),
        "config_sha256": ctx["config_sha256"],
        "inputs": [{"path": str(path), "sha256": sha256(path) if path.is_file() else None} for path in inputs],
        "outputs": [{"path": str(path), "sha256": sha256(path) if path.is_file() else None} for path in outputs],
        **details,
    }
    write_json(ctx["reports_dir"] / f"{stage}.json", report)
    return report


def load_preprocessing_config(
    config_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    overrides: list[str] | None = None,
) -> dict[str, Any]:
    config, source = load_experiment_config(config_path)
    for key, value in parse_overrides(overrides):
        set_dotted(config, key, value)
    if config.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Expected schema_version={SCHEMA_VERSION!r} in {source}")
    dataset = config.get("dataset")
    if not isinstance(dataset, dict) or not dataset.get("name"):
        raise ValueError("preprocessing config requires dataset.name")
    source_dir = source.parent
    data_root = resolve(dataset.get("root_dir", "."), source_dir)
    output = config.get("output", {})
    if not isinstance(output, dict):
        raise ValueError("preprocessing output must be an object")
    requested_output = output_dir or output.get("root_dir", "../../outputs/preprocessing")
    resolved_output = resolve(requested_output, source_dir)
    manifest = resolve(dataset.get("slide_manifest", "manifests/slides.csv"), data_root)
    channels_file = resolve(dataset["channel_names_file"], source_dir) if dataset.get("channel_names_file") else None
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return {
        "config": config,
        "source": source,
        "source_dir": source_dir,
        "data_root": data_root,
        "output_root": resolved_output,
        "manifest": manifest,
        "channels_file": channels_file,
        "reports_dir": resolved_output / "reports",
        "config_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
    }


def channels(ctx: dict[str, Any]) -> list[str]:
    """Target channel names, from ``dataset.channel_names`` or ``dataset.channel_names_file``."""
    dataset = ctx["config"]["dataset"]
    if dataset.get("channel_names") is not None:
        names = dataset["channel_names"]
    else:
        if ctx["channels_file"] is None:
            raise ValueError("dataset.channel_names or dataset.channel_names_file is required")
        with require_file(ctx["channels_file"], "channel-name file").open(encoding="utf-8") as handle:
            names = json.load(handle)
    if not isinstance(names, list) or not names or not all(isinstance(item, str) for item in names):
        raise ValueError("channel names must be a non-empty JSON string list")
    if len(set(names)) != len(names):
        raise ValueError("channel names must be unique")
    return list(names)


def read_array(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.load(path)
    if suffix in {".jpg", ".jpeg", ".png"}:
        from PIL import Image

        return np.asarray(Image.open(path))
    try:
        import tifffile
    except ImportError as exc:
        raise RuntimeError("TIFF input requires tifffile; install requirements-preprocessing.txt") from exc
    return np.asarray(tifffile.imread(path))


def channel_last(array: np.ndarray, expected_channels: int | None, axis: str | int = "auto") -> np.ndarray:
    if array.ndim == 2:
        return array[..., None]
    if array.ndim > 3 and axis == "auto":
        # multi-dimensional TIFF series (e.g. cycles x channels x Y x X): planes in page order
        array = array.reshape(-1, *array.shape[-2:])
    if array.ndim != 3:
        raise ValueError(f"Expected a 2D/3D image, received shape {array.shape}")
    if axis != "auto":
        return np.moveaxis(array, int(axis), -1)
    if expected_channels is not None:
        candidates = [index for index, size in enumerate(array.shape) if size == expected_channels]
        if len(candidates) == 1:
            return np.moveaxis(array, candidates[0], -1)
    if array.shape[0] < min(array.shape[1:]) and array.shape[-1] > array.shape[0]:
        return np.moveaxis(array, 0, -1)
    return array


def rgb_image(array: np.ndarray) -> np.ndarray:
    he = np.asarray(array)
    if he.ndim == 2:
        he = np.repeat(he[..., None], 3, axis=-1)
    elif he.ndim == 3 and he.shape[0] in {3, 4} and he.shape[-1] not in {3, 4}:
        he = np.moveaxis(he, 0, -1)
    he = he[..., :3]
    if he.dtype != np.uint8:
        data = he.astype(np.float32)
        finite = data[np.isfinite(data)]
        if finite.size == 0:
            return np.zeros(he.shape, dtype=np.uint8)
        low, high = np.percentile(finite, [1, 99])
        if high <= low:
            return np.zeros(he.shape, dtype=np.uint8)
        he = np.uint8(np.clip((data - low) / (high - low), 0.0, 1.0) * 255)
    return np.ascontiguousarray(he)
