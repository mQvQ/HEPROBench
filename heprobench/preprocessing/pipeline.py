"""Stage plan, configuration checks and the ``heprobench preprocess`` entry point."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .common import SCHEMA_VERSION, STAGES, channels, load_preprocessing_config, utc_now, write_json
from .stages_cells import run_cell_extract, run_gate, run_segment
from .stages_image import run_normalize, run_patch_qc, run_register, run_registration_qc, run_split, run_tile

RUNNERS = {
    "split": run_split,
    "register": run_register,
    "registration-qc": run_registration_qc,
    "tile": run_tile,
    "normalize": run_normalize,
    "patch-qc": run_patch_qc,
    "segment": run_segment,
    "cell-extract": run_cell_extract,
    "gate": run_gate,
}


def validate_preprocessing_config(ctx: dict[str, Any]) -> list[str]:
    config = ctx["config"]
    dataset = config["dataset"]
    names = channels(ctx)
    if dataset.get("channel_count") is not None and int(dataset["channel_count"]) != len(names):
        raise ValueError(f"dataset.channel_count={dataset['channel_count']} does not match {len(names)} channel names")
    access = dataset.get("access", {})
    if access and access.get("data_in_repository") is not False:
        raise ValueError("Dataset preprocessing configs must set access.data_in_repository=false")
    tiling = config.get("tiling", {})
    if tiling:
        indices = [int(v) for v in tiling.get("retained_channel_indices", range(len(names)))]
        if len(indices) != len(names):
            raise ValueError("tiling.retained_channel_indices must match the channel names")
        raw_count = tiling.get("raw_channel_count")
        if not indices or min(indices) < 0 or (raw_count is not None and max(indices) >= int(raw_count)):
            raise ValueError("tiling.retained_channel_indices must be within tiling.raw_channel_count")
        if str(tiling.get("edge_tiles", "pad")) not in {"pad", "drop"}:
            raise ValueError("tiling.edge_tiles must be 'pad' or 'drop'")
        fov = tiling.get("fov_size_px")
        patch = int(tiling.get("patch_size", 256))
        if fov is not None and (int(fov) < patch or int(fov) % patch):
            raise ValueError("tiling.fov_size_px must be null or a positive multiple of patch_size")
    method = str(config.get("registration", {}).get("method", "valis")).lower().replace("-", "_")
    if method not in {"valis", "identity", "pre_registered"}:
        raise ValueError("registration.method must be one of: valis, identity, pre_registered")
    patch_qc = config.get("patch_qc", {})
    if patch_qc.get("enabled", True) and patch_qc.get("nuclear_channel") is not None:
        if patch_qc["nuclear_channel"] not in names:
            raise ValueError(f"Unknown patch_qc.nuclear_channel: {patch_qc['nuclear_channel']!r}")
        ref = patch_qc.get("std_reference") or {}
        if ref.get("channel") is not None and ref["channel"] not in names:
            raise ValueError(f"Unknown patch_qc.std_reference.channel: {ref['channel']!r}")
    segmentation = config.get("segmentation", {})
    if str(segmentation.get("method", "mesmer")).lower() in {"mesmer", "auto"} and segmentation:
        required = [str(segmentation.get("nuclear_channel", "")), *segmentation.get("boundary_channels", [])]
        unknown = sorted({name for name in required if name not in names})
        if unknown:
            raise ValueError(f"Unknown segmentation channels: {unknown}")
        if not segmentation.get("boundary_channels"):
            raise ValueError("segmentation.boundary_channels must contain at least one marker")
    warnings = []
    if config.get("registration_qc", {}).get("enabled", False):
        warnings.append("registration_qc.enabled: tiling waits for a manual accepted/rejected decision per FOV")
    return warnings


def _default_stages(ctx: dict[str, Any]) -> list[str]:
    configured = ctx["config"].get("pipeline", {}).get("stages")
    if configured:
        return [str(stage) for stage in configured]
    enabled_qc = bool(ctx["config"].get("registration_qc", {}).get("enabled", False))
    return [stage for stage in STAGES if stage != "registration-qc" or enabled_qc]


def run_preprocessing(
    config_path: str | Path,
    *,
    stages: list[str] | None = None,
    output_dir: str | Path | None = None,
    overrides: list[str] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    ctx = load_preprocessing_config(config_path, output_dir=output_dir, overrides=overrides)
    warnings = validate_preprocessing_config(ctx)
    requested = list(stages or ["all"])
    if "all" in requested:
        requested = _default_stages(ctx)
    unknown = sorted(set(requested).difference(STAGES))
    if unknown:
        raise ValueError(f"Unknown preprocessing stages: {', '.join(unknown)}")
    plan = {
        "schema": SCHEMA_VERSION,
        "dataset": ctx["config"]["dataset"]["name"],
        "config": str(ctx["source"]),
        "data_root": str(ctx["data_root"]),
        "output_root": str(ctx["output_root"]),
        "stages": requested,
        "dry_run": bool(dry_run),
        "channel_count": len(channels(ctx)),
        "access_status": ctx["config"]["dataset"].get("access", {}).get("status", "unspecified"),
        "warnings": warnings,
    }
    if dry_run:
        return plan
    ctx["output_root"].mkdir(parents=True, exist_ok=True)
    write_json(
        ctx["output_root"] / "resolved_preprocessing_config.json",
        {**ctx["config"], "_heprobench": {"source_config": str(ctx["source"]), "data_root": str(ctx["data_root"]),
                                          "output_root": str(ctx["output_root"]), "config_sha256": ctx["config_sha256"],
                                          "resolved_at": utc_now()}},
    )
    for stage in requested:
        RUNNERS[stage](ctx)
    reports = []
    for stage in STAGES:
        path = ctx["reports_dir"] / f"{stage}.json"
        if path.is_file():
            reports.append(json.loads(path.read_text(encoding="utf-8")))
    manifest = {**plan, "dry_run": False, "completed_at": utc_now(), "stages_completed_this_run": requested, "reports": reports}
    write_json(ctx["output_root"] / "preprocessing_manifest.json", manifest)
    return manifest
