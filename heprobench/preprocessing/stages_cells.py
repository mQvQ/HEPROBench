"""Cell stages: segment (Mesmer or supplied masks), cell-extract, gate (GMM positivity labels)."""
from __future__ import annotations

import importlib.util
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from . import ops
from .common import channels, read_csv, relative, require_file, resolve, stage_report, write_csv, write_json


def _by_fov(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["fov_name"]].append(row)
    for fov, fov_rows in grouped.items():
        if len({row["slide_name"] for row in fov_rows}) != 1:
            raise ValueError(f"FOV {fov!r} is associated with multiple slide names")
    return dict(sorted(grouped.items()))


def _mosaic(ctx: dict[str, Any], fov_rows: list[dict[str, str]], column: str, indices: list[int]) -> np.ndarray:
    patch = int(ctx["config"].get("tiling", {}).get("patch_size", 256))
    height = (max(int(r["fov_row"]) for r in fov_rows) + 1) * patch
    width = (max(int(r["fov_col"]) for r in fov_rows) + 1) * patch
    mosaic = np.zeros((height, width, len(indices)), dtype=np.float64)
    for row in fov_rows:
        y, x = int(row["fov_row"]) * patch, int(row["fov_col"]) * patch
        mosaic[y : y + patch, x : x + patch] = np.load(ctx["output_root"] / row[column])[..., indices]
    return mosaic


def _segmentation_method(cfg: dict[str, Any]) -> str:
    method = str(cfg.get("method", "mesmer")).lower()
    if method == "auto":
        return "mesmer" if importlib.util.find_spec("deepcell") is not None else "masks_from_directory"
    if method not in {"mesmer", "masks_from_directory", "fov_masks"}:
        raise ValueError("segmentation.method must be mesmer, masks_from_directory, fov_masks or auto")
    return method


def run_segment(ctx: dict[str, Any]) -> dict[str, Any]:
    source = require_file(ctx["output_root"] / "manifests" / "patches_normalized.csv", "normalized patch manifest")
    rows = read_csv(source)
    names = channels(ctx)
    cfg = ctx["config"].get("segmentation", {})
    patch = int(ctx["config"].get("tiling", {}).get("patch_size", 256))
    method = _segmentation_method(cfg)
    app = None
    if method == "mesmer":
        try:
            from deepcell.applications import Mesmer
        except ImportError as exc:
            raise RuntimeError("Mesmer segmentation requires DeepCell; see requirements-preprocessing.txt") from exc
        app = Mesmer()
        nuclear = [names.index(str(cfg["nuclear_channel"]))]
        boundary = [names.index(name) for name in cfg["boundary_channels"]]
        column = "target_raw_path" if str(cfg.get("input", "raw")) == "raw" else "target_path"
    elif method == "masks_from_directory":
        masks_dir = resolve(cfg.get("masks_dir", "masks"), ctx["data_root"])
        template = str(cfg.get("mask_filename", "{sample_id}_patch_{fov_row:03d}_{fov_col:03d}.npy"))
    else:
        from .common import read_array

        mask_col = ctx["config"]["dataset"].get("columns", {}).get("mask_path", "mask_path")
        manifest = {r["sample_id"]: r for r in read_csv(ctx["output_root"] / "manifests" / "slides_with_split.csv")}
    output_rows, missing_masks = [], 0
    next_id: dict[str, int] = defaultdict(int)
    for fov_name, fov_rows in _by_fov(rows).items():
        slide = fov_rows[0]["slide_name"]
        if method == "mesmer":
            model_input = ops.mesmer_input(_mosaic(ctx, fov_rows, column, nuclear)[..., 0],
                                           _mosaic(ctx, fov_rows, column, boundary))
            kwargs: dict[str, Any] = {"postprocess_kwargs_whole_cell": {"maxima_algorithm": str(cfg.get("maxima_algorithm", "peak_local_max"))}}
            if cfg.get("image_mpp") is not None:
                kwargs["image_mpp"] = float(cfg["image_mpp"])
            labels = np.asarray(app.predict(model_input, **kwargs)).squeeze().astype(np.int32)
            tiles = {(int(r["fov_row"]), int(r["fov_col"])): labels[int(r["fov_row"]) * patch : (int(r["fov_row"]) + 1) * patch,
                                                                    int(r["fov_col"]) * patch : (int(r["fov_col"]) + 1) * patch]
                     for r in fov_rows}
        elif method == "fov_masks":
            sample = manifest[fov_rows[0]["sample_id"]]
            if fov_rows[0]["fov_name"] != sample["fov_name"]:
                raise ValueError("segmentation.method=fov_masks needs one FOV per sample (no fov_size_px or region crop)")
            labels = np.asarray(read_array(resolve(sample[mask_col], ctx["data_root"]))).astype(np.int32)
            labels = ops.pad_to_multiple(labels, patch, 0)
            tiles = {(int(r["fov_row"]), int(r["fov_col"])): labels[int(r["fov_row"]) * patch : (int(r["fov_row"]) + 1) * patch,
                                                                    int(r["fov_col"]) * patch : (int(r["fov_col"]) + 1) * patch]
                     for r in fov_rows}
        else:
            tiles = {}
            for r in fov_rows:
                path = masks_dir / template.format(**{**r, "fov_row": int(r["fov_row"]), "fov_col": int(r["fov_col"]),
                                                      "row": int(r["row"]), "col": int(r["col"]),
                                                      "stem": Path(r["target_raw_path"]).stem})
                if path.is_file():
                    tiles[(int(r["fov_row"]), int(r["fov_col"]))] = np.load(path).astype(np.int32)
                else:
                    tiles[(int(r["fov_row"]), int(r["fov_col"]))] = np.zeros((patch, patch), dtype=np.int32)
                    missing_masks += 1
        offset = next_id[slide]
        for r in fov_rows:
            mask = tiles[(int(r["fov_row"]), int(r["fov_col"]))].copy()
            if offset:
                mask[mask > 0] += offset
            next_id[slide] = max(next_id[slide], int(mask.max(initial=0)))
            mask_path = ctx["output_root"] / "patches" / "masks" / fov_name / Path(r["target_raw_path"]).name
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(mask_path, mask)
            output_rows.append({**r, "mask_path": relative(mask_path, ctx["output_root"])})
    destination = ctx["output_root"] / "manifests" / "patches_with_masks.csv"
    write_csv(destination, output_rows)
    qc_rows = read_csv(require_file(ctx["output_root"] / "manifests" / "patch_qc.csv", "patch QC table"))
    lookup = {(r["fov_name"], r["fov_row"], r["fov_col"]): r["mask_path"] for r in output_rows}
    split_outputs = []
    for split in ops.SPLITS:
        selected = [{**r, "mask_path": lookup[(r["fov_name"], r["fov_row"], r["fov_col"])]}
                    for r in qc_rows if r["split"] == split and int(r["qc_pass"]) == 1]
        path = ctx["output_root"] / "splits" / f"{split}.csv"
        write_csv(path, selected, list(qc_rows[0]) + ["mask_path"] if qc_rows else ["mask_path"])
        split_outputs.append(path)
    details: dict[str, Any] = {"n_fovs": len({r["fov_name"] for r in output_rows}), "method": method}
    if method == "mesmer":
        details.update(nuclear_channel=cfg["nuclear_channel"], boundary_channels=list(cfg["boundary_channels"]),
                       input=cfg.get("input", "raw"), image_mpp=cfg.get("image_mpp"),
                       maxima_algorithm=cfg.get("maxima_algorithm", "peak_local_max"))
    elif method == "masks_from_directory":
        details.update(masks_dir=str(masks_dir), missing_mask_tiles=missing_masks)
    else:
        details.update(mask_column=mask_col)
    return stage_report(ctx, "segment", inputs=[source], outputs=[destination, *split_outputs], details=details)


def run_cell_extract(ctx: dict[str, Any]) -> dict[str, Any]:
    source = require_file(ctx["output_root"] / "manifests" / "patches_with_masks.csv", "masked patch manifest")
    rows = read_csv(source)
    qc_rows = read_csv(require_file(ctx["output_root"] / "manifests" / "patch_qc.csv", "patch QC table"))
    names = channels(ctx)
    patch = int(ctx["config"].get("tiling", {}).get("patch_size", 256))
    passing = {(r["fov_name"], int(r["fov_row"]), int(r["fov_col"])) for r in qc_rows
               if int(r["qc_pass"]) == 1 and r["split"] in ops.SPLITS}
    cells: list[dict[str, Any]] = []
    for fov_name, fov_rows in _by_fov(rows).items():
        masks = {id(r): np.load(ctx["output_root"] / r["mask_path"]) for r in fov_rows}
        ids = np.unique(np.concatenate([np.unique(m) for m in masks.values()]))
        ids = ids[ids > 0]
        if ids.size == 0:
            continue
        accumulator = ops.CellAccumulator(ids, len(names))
        for r in fov_rows:
            accumulator.add(masks[id(r)], np.load(ctx["output_root"] / r["target_path"]),
                            np.load(ctx["output_root"] / r["target_raw_path"]),
                            int(r["fov_row"]) * patch, int(r["fov_col"]) * patch)
        table = accumulator.finalize(patch)
        origin_y = (int(fov_rows[0]["row"]) - int(fov_rows[0]["fov_row"])) * patch
        origin_x = (int(fov_rows[0]["col"]) - int(fov_rows[0]["fov_col"])) * patch
        for k, cell_id in enumerate(table["cell_id"].tolist()):
            pr, pc = int(table["patch_row"][k]), int(table["patch_col"][k])
            cell: dict[str, Any] = {
                "slide_name": fov_rows[0]["slide_name"],
                "fov_name": fov_name,
                "global_cell_id": int(cell_id),
                "split": fov_rows[0]["split"],
                "area": int(table["area"][k]),
                "centroid_y": float(table["centroid_y"][k]),
                "centroid_x": float(table["centroid_x"][k]),
                "global_centroid_y": float(table["centroid_y"][k]) + origin_y,
                "global_centroid_x": float(table["centroid_x"][k]) + origin_x,
                "patch_row": pr,
                "patch_col": pc,
                "is_eval_cell": int((fov_name, pr, pc) in passing),
            }
            for index, channel in enumerate(names):
                cell[channel] = float(table["mean_norm"][k, index])
            for index, channel in enumerate(names):
                cell[f"raw__{channel}"] = float(table["mean_raw"][k, index])
            cells.append(cell)
    destination = ctx["output_root"] / "cell_table.csv"
    fields = ["slide_name", "fov_name", "global_cell_id", "split", "area", "centroid_y", "centroid_x",
              "global_centroid_y", "global_centroid_x", "patch_row", "patch_col", "is_eval_cell",
              *names, *[f"raw__{name}" for name in names]]
    write_csv(destination, cells, fields)
    return stage_report(
        ctx,
        "cell-extract",
        inputs=[source],
        outputs=[destination],
        details={"n_cells": len(cells), "n_eval_cells": sum(c["is_eval_cell"] for c in cells),
                 "eval_rule": "cell centroid lies in a QC-passing patch of a split"},
    )


def run_gate(ctx: dict[str, Any]) -> dict[str, Any]:
    import pandas as pd

    source = require_file(ctx["output_root"] / "cell_table.csv", "cell table")
    table = pd.read_csv(source)
    names = channels(ctx)
    cfg = ctx["config"].get("gating", {})
    seed = int(cfg.get("seed", 42))
    cap = int(cfg.get("max_cells_per_marker", 500_000))
    min_cells = int(cfg.get("min_cells_to_fit", 2000))
    threshold = float(cfg.get("posterior_threshold", 0.5))
    sep_min = float(cfg.get("separation_min", 1.5))
    rate_min, rate_max = float(cfg.get("positive_rate_min", 0.01)), float(cfg.get("positive_rate_max", 0.99))
    fit_set = str(cfg.get("fit_cells", "all"))
    if fit_set not in {"all", "eval"}:
        raise ValueError("gating.fit_cells must be 'all' or 'eval'")
    fovs = sorted(table["fov_name"].astype(str).unique())
    fit_table = table if fit_set == "all" else table[table["is_eval_cell"] == 1]
    groups = {str(k): g for k, g in fit_table.groupby(fit_table["fov_name"].astype(str), sort=True)}
    values = {fov: groups[fov][names].to_numpy(np.float64).astype(np.float32) if fov in groups
              else np.empty((0, len(names)), np.float32) for fov in fovs}
    samples, totals = ops.collect_gmm_samples(
        fovs, values, positive_only=bool(cfg.get("positive_only_fit", True)), max_cells_per_marker=cap,
        per_fov_cap=int(cfg.get("per_fov_cap", 20_000)), min_cells_to_fit=min_cells, seed=seed)
    rng = np.random.default_rng(seed)
    params: dict[str, Any] = {}
    qc_rows: list[dict[str, Any]] = []
    eval_mask = table["is_eval_cell"].to_numpy() == 1
    for j, marker in enumerate(names):
        total = int(totals[j])
        x_all = table[marker].to_numpy(np.float64)
        if total < min_cells:
            params[marker] = {"status": "skip_low_samples", "n_samples": total}
            table[f"{marker}_score"], table[f"{marker}_pos"] = np.nan, ""
            qc_rows.append({"marker": marker, "n_samples_collected": total, "gating_valid": 0})
            continue
        model, info = ops.fit_marker_gmm(ops.cap_samples(samples[j], cap, rng), seed=seed)
        info.update(n_samples_collected=total, cap=cap, used_sampling=bool(total > cap))
        params[marker] = info
        probs = ops.posterior_high(model, x_all, info["high_component"])
        positive = probs > threshold
        table[f"{marker}_score"] = probs
        table[f"{marker}_pos"] = positive.astype(int)
        valid = np.isfinite(probs)
        rate_all = float(positive[valid].mean()) if valid.any() else float("nan")
        valid_eval = valid & eval_mask
        rate_eval = float(positive[valid_eval].mean()) if valid_eval.any() else float("nan")
        sep = ops.separation(info["means"], info["stds"])
        usable = bool(np.isfinite(sep) and np.isfinite(rate_all) and sep >= sep_min and rate_min <= rate_all <= rate_max)
        qc_rows.append({
            "marker": marker, "n_samples_collected": total, "n_samples_fit": info["n_samples_fit"],
            "used_sampling": int(info["used_sampling"]), "separation": sep,
            "n_valid_all": int(valid.sum()), "n_pos_all": int(positive[valid].sum()), "pos_rate_all": rate_all,
            "n_valid_eval": int(valid_eval.sum()), "n_pos_eval": int(positive[valid_eval].sum()), "pos_rate_eval": rate_eval,
            "gating_valid": int(usable),
        })
    base = ["slide_name", "fov_name", "global_cell_id", "split", "area", "centroid_y", "centroid_x",
            "global_centroid_y", "global_centroid_x", "patch_row", "patch_col", "is_eval_cell"]
    labeled = ctx["output_root"] / "cell_table_labeled.csv"
    annotations = ctx["output_root"] / "cell_annotations.csv"
    label_fields = [c for name in names for c in (name, f"{name}_pos")]
    table[base + label_fields + [f"{n}_score" for n in names]].to_csv(labeled, index=False)
    table.loc[eval_mask, base + label_fields].to_csv(annotations, index=False)
    params_path, qc_path = ctx["output_root"] / "gmm_params.json", ctx["output_root"] / "gmm_marker_qc.csv"
    write_json(params_path, params)
    write_csv(qc_path, qc_rows, ["marker", "n_samples_collected", "n_samples_fit", "used_sampling", "separation",
                                 "n_valid_all", "n_pos_all", "pos_rate_all", "n_valid_eval", "n_pos_eval",
                                 "pos_rate_eval", "gating_valid"])
    return stage_report(
        ctx,
        "gate",
        inputs=[source],
        outputs=[labeled, annotations, params_path, qc_path],
        details={
            "n_cells": int(len(table)), "n_eval_cells": int(eval_mask.sum()), "n_fovs": len(fovs),
            "fit_cells": fit_set, "max_cells_per_marker": cap,
            "n_gating_valid_markers": sum(int(r["gating_valid"]) for r in qc_rows),
            "rule": f"separation >= {sep_min} and {rate_min} <= positive rate over all cells <= {rate_max}",
        },
    )
