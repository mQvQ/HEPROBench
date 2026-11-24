"""Image stages: split, register, registration-qc, tile, normalize, patch-qc."""
from __future__ import annotations

import io
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from . import ops
from .common import (
    as_nonnegative_int,
    canonical_identifiers,
    channel_last,
    channels,
    read_array,
    read_csv,
    relative,
    require_file,
    resolve,
    rgb_image,
    stage_report,
    write_csv,
    write_json,
)


# --------------------------------------------------------------------------- split
def _discover_samples(ctx: dict[str, Any]) -> list[dict[str, str]]:
    """Sample rows from a directory layout ``<root>/<sample>/<he_filename>`` + ``<target_filename>``."""
    cfg = ctx["config"]["dataset"]["discover"]
    he_name, target_name = str(cfg["he_filename"]), str(cfg["target_filename"])
    rows = []
    for he_path in sorted(ctx["data_root"].glob(f"*/{he_name}")):
        sample = he_path.parent.name
        target = he_path.parent / target_name
        if not target.is_file():
            raise FileNotFoundError(f"Missing {target_name} next to {he_path}")
        rows.append(
            {
                "sample_id": sample,
                "slide_id": sample,
                "fov_id": sample,
                "group_id": sample,
                "he_path": str(he_path.relative_to(ctx["data_root"])),
                "target_path": str(target.relative_to(ctx["data_root"])),
                "split": "",
            }
        )
    if not rows:
        raise FileNotFoundError(f"No */{he_name} found under {ctx['data_root']}")
    return rows


def run_split(ctx: dict[str, Any]) -> dict[str, Any]:
    dataset = ctx["config"]["dataset"]
    if dataset.get("discover") and not ctx["manifest"].is_file():
        rows, source = _discover_samples(ctx), ctx["data_root"]
    else:
        source = require_file(ctx["manifest"], "dataset sample manifest")
        rows = read_csv(source)
    if not rows:
        raise ValueError(f"Sample manifest contains no records: {source}")
    cfg = ctx["config"].get("split", {})
    columns = dataset.get("columns", {})
    group_col = str(cfg.get("group_column", "group_id"))
    split_col = str(cfg.get("split_column", "split"))
    required = {group_col, columns.get("he_path", "he_path"), columns.get("target_path", "target_path")}
    missing = sorted(required.difference(rows[0]))
    if missing:
        raise ValueError(f"Sample manifest is missing columns: {', '.join(missing)}")
    for row in rows:
        row["sample_id"], row["slide_name"], row["fov_name"] = canonical_identifiers(ctx, row)
        row["group_id"] = ops.group_key(row[group_col], cfg.get("group_pattern"))
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError(f"Sample IDs must be unique in {source}")

    assignments_file = cfg.get("assignments_file")
    existing = [str(row.get(split_col, "")).strip() for row in rows]
    if assignments_file:
        path = require_file(resolve(assignments_file, ctx["source_dir"]), "split assignment table")
        key_col = str(cfg.get("assignments_key_column", "sample_id"))
        table = {r[key_col]: r[cfg.get("assignments_split_column", "split")] for r in read_csv(path)}
        unknown = [row["sample_id"] for row in rows if row["sample_id"] not in table]
        if unknown:
            raise ValueError(f"Samples missing from {path}: {unknown[:5]}")
        for row in rows:
            row[split_col] = table[row["sample_id"]]
        mode = "assignments_file"
    elif bool(cfg.get("reuse_existing", True)) and all(value in ops.SPLITS for value in existing):
        mode = "reused_existing"
    else:
        assignment = ops.assign_group_splits(
            [row["group_id"] for row in rows],
            ratios=cfg.get("ratios"),
            seed=int(cfg.get("seed", 42)),
            order=str(cfg.get("group_order", "first_appearance")),
        )
        for row in rows:
            row[split_col] = assignment[row["group_id"]]
        mode = "seeded_group_shuffle"
    by_group: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        row["split"] = row[split_col]
        by_group[row["group_id"]].add(row["split"])
    mixed = sorted(group for group, values in by_group.items() if len(values) > 1)
    destination = ctx["output_root"] / "manifests" / "slides_with_split.csv"
    write_csv(destination, rows)
    counts = {name: sum(row["split"] == name for row in rows) for name in ops.SPLITS}
    return stage_report(
        ctx,
        "split",
        inputs=[source] if source.is_file() else [],
        outputs=[destination],
        details={"mode": mode, "sample_counts": counts, "n_groups": len(by_group), "groups_in_several_splits": mixed},
    )


# --------------------------------------------------------------------------- register
def _resample_he(source: Path, destination: Path, cfg: dict[str, Any], row: dict[str, str]) -> Path:
    """Resample an H&E image from ``source_mpp`` to ``target_mpp`` with cv2 INTER_AREA.

    ``source_mpp_column`` / ``target_mpp_column`` take per-sample values from the manifest.
    """
    import cv2
    import tifffile

    image = rgb_image(read_array(source))
    source_mpp = float(row[cfg["source_mpp_column"]]) if cfg.get("source_mpp_column") else float(cfg["source_mpp"])
    target_mpp = float(row[cfg["target_mpp_column"]]) if cfg.get("target_mpp_column") else float(cfg["target_mpp"])
    scale = source_mpp / target_mpp
    height, width = image.shape[:2]
    if str(cfg.get("shape_rounding", "round")) == "floor_divide":
        new_h, new_w = int(height // (1 / scale)), int(width // (1 / scale))
    else:
        new_h, new_w = max(1, int(round(height * scale))), max(1, int(round(width * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    if cfg.get("jpeg_quality") is not None:
        from PIL import Image

        buffer = io.BytesIO()
        Image.fromarray(resized).save(buffer, format="JPEG", quality=int(cfg["jpeg_quality"]))
        resized = np.asarray(Image.open(io.BytesIO(buffer.getvalue())).convert("RGB"))
    destination.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(destination, resized, photometric="rgb")
    return destination


def run_register(ctx: dict[str, Any]) -> dict[str, Any]:
    source = require_file(ctx["output_root"] / "manifests" / "slides_with_split.csv", "split manifest")
    rows = read_csv(source)
    cfg = ctx["config"].get("registration", {})
    columns = ctx["config"]["dataset"].get("columns", {})
    he_col = columns.get("he_path", "he_path")
    target_cols = [columns.get("target_path", "target_path"), *columns.get("extra_target_paths", [])]
    method = str(cfg.get("method", "valis")).strip().lower().replace("-", "_")
    if method not in {"valis", "identity", "pre_registered"}:
        raise ValueError("registration.method must be one of: valis, identity, pre_registered")
    reference = str(cfg.get("reference_modality", "multiplex")).lower()
    if reference not in {"multiplex", "h&e", "he"}:
        raise ValueError("registration.reference_modality must be 'multiplex' or 'H&E'")
    valis = None
    if method == "valis":
        try:
            from valis import registration as valis
        except ImportError as exc:
            raise RuntimeError("Registration requires valis-wsi; install requirements-preprocessing.txt") from exc
    registered_rows: list[dict[str, Any]] = []
    for row in rows:
        sample_id = row["sample_id"]
        he_path = require_file(resolve(row[he_col], ctx["data_root"]), f"H&E image for {sample_id}")
        targets = [require_file(resolve(row[c], ctx["data_root"]), f"multiplex image for {sample_id}") for c in target_cols]
        pair_dir = ctx["output_root"] / "registration" / sample_id
        if cfg.get("he_resample"):
            he_path = _resample_he(he_path, pair_dir / "inputs_resampled" / "he_resampled.tif", cfg["he_resample"], row)
        if method in {"identity", "pre_registered"}:
            registered_rows.append(
                {
                    **row,
                    "registered_he_path": str(he_path),
                    "registered_target_paths": json.dumps([str(path) for path in targets]),
                    "registration_error_csv": "",
                    "registration_status": "pre_registered",
                }
            )
            continue
        input_dir, result_dir, registered_dir = pair_dir / "inputs", pair_dir / "valis", pair_dir / "registered"
        input_dir.mkdir(parents=True, exist_ok=True)
        registered_dir.mkdir(parents=True, exist_ok=True)
        he_link = input_dir / f"he{''.join(he_path.suffixes[-2:]) if he_path.name.endswith('.ome.tiff') else he_path.suffix}"
        target_links = [input_dir / f"target_{k}{path.suffix}" for k, path in enumerate(targets)]
        for link, original in [(he_link, he_path), *zip(target_links, targets)]:
            if not link.exists():
                link.symlink_to(original)
        reference_link = target_links[0] if reference == "multiplex" else he_link
        moving = [link for link in [he_link, *target_links] if link != reference_link]
        outputs = {link: registered_dir / f"{link.name.split('.')[0]}_registered.ome.tiff" for link in moving}
        error_csv = result_dir / "registration_error.csv"
        if not all(path.exists() for path in outputs.values()) or not bool(cfg.get("skip_existing", True)):
            assert valis is not None
            kwargs: dict[str, Any] = {}
            if cfg.get("align_to_reference") is not None:
                kwargs["align_to_reference"] = bool(cfg["align_to_reference"])
            registrar = valis.Valis(str(input_dir), str(result_dir), reference_img_f=reference_link.name, **kwargs)
            _, _, error_df = registrar.register()
            error_csv.parent.mkdir(parents=True, exist_ok=True)
            error_df.to_csv(error_csv, index=False)
            for link, destination in outputs.items():
                warp_kwargs: dict[str, Any] = {
                    "dst_f": str(destination),
                    "level": int(cfg.get("level", 0)),
                    "crop": str(cfg.get("crop", "reference")),
                    "Q": int(cfg.get("quality", 85)),
                }
                if cfg.get("non_rigid") is not None:
                    warp_kwargs["non_rigid"] = bool(cfg["non_rigid"])
                registrar.get_slide(link.name).warp_and_save_slide(**warp_kwargs)
        registered = {link: outputs.get(link, original) for link, original in [(he_link, he_path), *zip(target_links, targets)]}
        registered_rows.append(
            {
                **row,
                "registered_he_path": str(registered[he_link]),
                "registered_target_paths": json.dumps([str(registered[link]) for link in target_links]),
                "registration_error_csv": str(error_csv),
                "registration_status": "completed",
            }
        )
    if valis is not None:
        try:
            valis.kill_jvm()
        except Exception:
            pass
    destination = ctx["output_root"] / "manifests" / "registered_slides.csv"
    write_csv(destination, registered_rows)
    return stage_report(
        ctx,
        "register",
        inputs=[source],
        outputs=[destination],
        details={"n_registered": len(registered_rows), "method": method, "reference_modality": reference},
    )


# --------------------------------------------------------------------------- registration QC (optional)
def _target_stack(ctx: dict[str, Any], row: dict[str, str]) -> np.ndarray:
    tiling = ctx["config"].get("tiling", {})
    paths = json.loads(row["registered_target_paths"])
    raw_count = tiling.get("raw_channel_count")
    arrays = [
        channel_last(read_array(Path(path)), int(raw_count) if raw_count and len(paths) == 1 else None,
                     tiling.get("target_channel_axis", "auto"))
        for path in paths
    ]
    if len(arrays) == 1:
        return arrays[0]
    height = min(array.shape[0] for array in arrays)
    width = min(array.shape[1] for array in arrays)
    return np.concatenate([array[:height, :width] for array in arrays], axis=-1)


def run_registration_qc(ctx: dict[str, Any]) -> dict[str, Any]:
    """Optional manual checkpoint: writes an overlay per FOV and a decision table."""
    from PIL import Image

    source = require_file(ctx["output_root"] / "manifests" / "registered_slides.csv", "registered manifest")
    rows = read_csv(source)
    destination = ctx["output_root"] / "registration_qc" / "registration_qc.csv"
    cfg = ctx["config"].get("registration_qc", {})
    previous = {row["sample_id"]: row for row in read_csv(destination)} if destination.exists() else {}
    raw_nuclear = int(cfg.get("raw_nuclear_channel_index", 0))
    max_side = int(cfg.get("thumbnail_max_side", 1024))
    output_rows: list[dict[str, Any]] = []
    for row in rows:
        he = rgb_image(read_array(Path(row["registered_he_path"])))
        target = _target_stack(ctx, row)
        h_ref = 255 - he[..., 0]
        nuclear = rgb_image(target[..., raw_nuclear])[..., 0]
        height, width = min(h_ref.shape[0], nuclear.shape[0]), min(h_ref.shape[1], nuclear.shape[1])
        scale = min(1.0, max_side / max(height, width))
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        thumbs = [np.asarray(Image.fromarray(a[:height, :width]).resize(size, Image.Resampling.BILINEAR)) for a in (h_ref, nuclear)]
        overlay = np.stack([thumbs[0], thumbs[1], np.zeros_like(thumbs[0])], axis=-1)
        overlay_path = ctx["output_root"] / "registration_qc" / "overlays" / f"{row['sample_id']}.jpg"
        overlay_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(overlay).save(overlay_path, quality=90)
        old = previous.get(row["sample_id"], {})
        output_rows.append({**row, "overlay_path": str(overlay_path), "decision": old.get("decision", "pending"),
                            "notes": old.get("notes", "")})
    write_csv(destination, output_rows)
    decisions: dict[str, int] = defaultdict(int)
    for row in output_rows:
        decisions[str(row["decision"]).strip().lower()] += 1
    return stage_report(
        ctx,
        "registration-qc",
        inputs=[source],
        outputs=[destination],
        details={"decision_counts": dict(decisions),
                 "instruction": "Set decision to accepted or rejected for every FOV before tiling."},
    )


def _registered_rows(ctx: dict[str, Any]) -> tuple[list[dict[str, str]], Path]:
    qc_cfg = ctx["config"].get("registration_qc", {})
    if bool(qc_cfg.get("enabled", False)):
        source = require_file(ctx["output_root"] / "registration_qc" / "registration_qc.csv", "registration QC table")
        rows = read_csv(source)
        decisions = [row.get("decision", "").strip().lower() for row in rows]
        if any(value not in {"accepted", "rejected"} for value in decisions):
            raise RuntimeError(f"Registration QC is incomplete: set every decision to accepted or rejected in {source}")
        return [row for row, value in zip(rows, decisions) if value == "accepted"], source
    source = require_file(ctx["output_root"] / "manifests" / "registered_slides.csv", "registered manifest")
    return read_csv(source), source


# --------------------------------------------------------------------------- tile
def _write_he_tile(patch: np.ndarray, path: Path, encoding: dict[str, Any]) -> Path:
    """Write one H&E tile; on failure of ``library`` use ``fallback_library`` (recorded in ``encoding["used"]``)."""
    library = str(encoding.get("used", encoding.get("library", "pil"))).lower()
    try:
        written = _encode_he_tile(patch, path, {**encoding, "library": library})
    except Exception:
        if not encoding.get("fallback_library") or library == str(encoding["fallback_library"]).lower():
            raise
        library = str(encoding["fallback_library"]).lower()
        written = _encode_he_tile(patch, path, {**encoding, "library": library,
                                                "quality": encoding.get("fallback_quality", encoding.get("quality"))})
    encoding["used"] = library
    return written


def _encode_he_tile(patch: np.ndarray, path: Path, encoding: dict[str, Any]) -> Path:
    library = str(encoding.get("library", "pil")).lower()
    quality = encoding.get("quality")
    path = path.with_suffix(str(encoding.get("extension", ".tif" if library == "tifffile" else ".jpg")))
    path.parent.mkdir(parents=True, exist_ok=True)
    if library == "pil":
        from PIL import Image

        Image.fromarray(patch).save(path, quality=int(75 if quality is None else quality))
    elif library == "cv2":
        import cv2

        params = [] if quality is None else [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
        cv2.imwrite(str(path), np.ascontiguousarray(patch[..., ::-1]), params)
    elif library == "pyvips":
        import pyvips

        image = pyvips.Image.new_from_array(np.ascontiguousarray(patch))
        image.write_to_file(str(path), **({} if quality is None else {"Q": int(quality)}))
    elif library == "tifffile":
        import tifffile

        tifffile.imwrite(path, patch)
    else:
        raise ValueError("tiling.he_encoding.library must be pil, cv2, pyvips or tifffile")
    return path


def _jpeg_roundtrip(image: np.ndarray, quality: int) -> np.ndarray:
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG", quality=int(quality))
    return np.asarray(Image.open(io.BytesIO(buffer.getvalue())).convert("RGB"))


def _frames(ctx: dict[str, Any], row: dict[str, str], he: np.ndarray, target: np.ndarray):
    """FOV frames of one registered sample: the whole pair, a listed region, or a 2048 grid."""
    cfg = ctx["config"].get("tiling", {})
    columns = ctx["config"]["dataset"].get("columns", {})
    region_x = row.get(columns.get("region_x_px", "region_x_px"), "")
    region_y = row.get(columns.get("region_y_px", "region_y_px"), "")
    fov_size = cfg.get("fov_size_px")
    height, width = min(he.shape[0], target.shape[0]), min(he.shape[1], target.shape[1])
    if str(region_x).strip() != "" and str(region_y).strip() != "":
        size = int(cfg.get("region_size_px", fov_size or 2048))
        x0, y0 = as_nonnegative_int(region_x, "region_x_px"), as_nonnegative_int(region_y, "region_y_px")
        yield row["fov_name"], y0, x0, he[y0 : y0 + size, x0 : x0 + size], target[y0 : y0 + size, x0 : x0 + size]
    elif fov_size:
        size = int(fov_size)
        for y0 in range(0, height, size):
            for x0 in range(0, width, size):
                name = f"{row['fov_name']}_fov_{y0 // size:03d}_{x0 // size:03d}"
                yield name, y0, x0, he[y0 : y0 + size, x0 : x0 + size], target[y0 : y0 + size, x0 : x0 + size]
    else:
        yield row["fov_name"], 0, 0, he[:height, :width], target[:height, :width]


def run_tile(ctx: dict[str, Any]) -> dict[str, Any]:
    rows, source = _registered_rows(ctx)
    cfg = ctx["config"].get("tiling", {})
    patch_size = int(cfg.get("patch_size", 256))
    if int(cfg.get("stride", patch_size)) != patch_size:
        raise ValueError("The FOV-level cell pipeline requires non-overlapping patches")
    edge_tiles = str(cfg.get("edge_tiles", "pad"))
    names = channels(ctx)
    retained = [int(value) for value in cfg.get("retained_channel_indices", range(len(names)))]
    encoding = dict(cfg.get("he_encoding", {"library": "pil", "quality": 75}))
    region_quality = encoding.get("region_jpeg_quality")
    qc_aux = ctx["config"].get("patch_qc", {}).get("std_reference", {}) or {}
    aux_index = qc_aux.get("raw_channel_index")
    columns = ctx["config"]["dataset"].get("columns", {})
    origin_y_col = str(columns.get("origin_y_px", "origin_y_px"))
    origin_x_col = str(columns.get("origin_x_px", "origin_x_px"))
    patch_rows: list[dict[str, Any]] = []
    for row in rows:
        sample_id, slide_name = row["sample_id"], row["slide_name"]
        origin_y = as_nonnegative_int(row.get(origin_y_col, 0), origin_y_col)
        origin_x = as_nonnegative_int(row.get(origin_x_col, 0), origin_x_col)
        if origin_y % patch_size or origin_x % patch_size:
            raise ValueError(f"FOV origins for {sample_id} must be multiples of patch_size={patch_size}")
        he_full = rgb_image(read_array(Path(row["registered_he_path"])))
        target_full = _target_stack(ctx, row)
        if max(retained) >= target_full.shape[-1] or (aux_index is not None and int(aux_index) >= target_full.shape[-1]):
            raise ValueError(f"Retained channel index exceeds available channels for {sample_id}: {target_full.shape}")
        for fov_name, y0, x0, he, target in _frames(ctx, row, he_full, target_full):
            if region_quality is not None:
                he = _jpeg_roundtrip(he, int(region_quality))
            fov_h, fov_w = min(he.shape[0], target.shape[0]), min(he.shape[1], target.shape[1])
            he, target = he[:fov_h, :fov_w], target[:fov_h, :fov_w]
            aux = target[..., [int(aux_index)]] if aux_index is not None else None
            target = target[..., retained]
            if edge_tiles == "pad":
                he = ops.pad_to_multiple(he, patch_size, 255)
                target = ops.pad_to_multiple(target, patch_size, 0)
                aux = ops.pad_to_multiple(aux, patch_size, 0) if aux is not None else None
            prefix = sample_id if fov_name == row["fov_name"] else fov_name
            for y, x in ops.tile_origins(he.shape[0], he.shape[1], patch_size, edge_tiles):
                fov_row, fov_col = y // patch_size, x // patch_size
                stem = f"{prefix}_patch_{fov_row:03d}_{fov_col:03d}"
                he_path = _write_he_tile(he[y : y + patch_size, x : x + patch_size],
                                         ctx["output_root"] / "patches" / "he" / fov_name / stem, encoding)
                raw_path = ctx["output_root"] / "patches" / "target_raw" / fov_name / f"{stem}.npy"
                raw_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(raw_path, np.ascontiguousarray(target[y : y + patch_size, x : x + patch_size]))
                record = {
                    "slide_name": slide_name,
                    "sample_id": sample_id,
                    "fov_name": fov_name,
                    "group_id": row.get("group_id", ""),
                    "row": (origin_y + y0) // patch_size + fov_row,
                    "col": (origin_x + x0) // patch_size + fov_col,
                    "fov_row": fov_row,
                    "fov_col": fov_col,
                    "fov_height": fov_h,
                    "fov_width": fov_w,
                    "split": row["split"],
                    "image_path": relative(he_path, ctx["output_root"]),
                    "target_raw_path": relative(raw_path, ctx["output_root"]),
                }
                if aux is not None:
                    aux_path = ctx["output_root"] / "patches" / "qc_aux" / fov_name / f"{stem}.npy"
                    aux_path.parent.mkdir(parents=True, exist_ok=True)
                    np.save(aux_path, np.ascontiguousarray(aux[y : y + patch_size, x : x + patch_size]))
                    record["qc_aux_path"] = relative(aux_path, ctx["output_root"])
                patch_rows.append(record)
    keys = [(row["slide_name"], row["row"], row["col"]) for row in patch_rows]
    if len(keys) != len(set(keys)):
        raise ValueError(
            "Duplicate (slide_name,row,col) coordinates were generated. Give each FOV a unique slide_id "
            "or provide non-overlapping origin_y_px/origin_x_px values in the sample manifest."
        )
    destination = ctx["output_root"] / "manifests" / "patches_raw.csv"
    channel_destination = ctx["output_root"] / "channel_names.json"
    write_csv(destination, patch_rows)
    write_json(channel_destination, names)
    return stage_report(
        ctx,
        "tile",
        inputs=[source],
        outputs=[destination, channel_destination],
        details={
            "n_input_samples": len(rows),
            "n_fovs": len({row["fov_name"] for row in patch_rows}),
            "n_patches": len(patch_rows),
            "patch_size": patch_size,
            "edge_tiles": edge_tiles,
            "he_encoding": encoding,
        },
    )


# --------------------------------------------------------------------------- normalize
def _quantiles_from_file(ctx: dict[str, Any], cfg: dict[str, Any], names: list[str]) -> np.ndarray:
    path = require_file(resolve(cfg["quantiles_file"], ctx["data_root"]), "normalization quantile file")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if cfg.get("quantiles_key"):
        payload = payload[cfg["quantiles_key"]]
    field = str(cfg.get("quantiles_field", "p99.9"))
    values = []
    for name in names:
        if name not in payload:
            raise ValueError(f"Channel {name!r} is missing from {path}")
        value = payload[name]
        values.append(float(value[field] if isinstance(value, dict) else value))
    return np.asarray(values, dtype=np.float64)


def _fit_quantiles(ctx: dict[str, Any], cfg: dict[str, Any], rows: list[dict[str, str]], names: list[str]) -> tuple[np.ndarray, int]:
    try:
        from tdigest import TDigest
    except ImportError as exc:
        raise RuntimeError("Normalization requires tdigest; install requirements-preprocessing.txt") from exc
    fit_split = str(cfg.get("fit_split", "train"))
    fit_rows = [row for row in rows if fit_split == "all" or row["split"] == fit_split]
    if not fit_rows:
        raise ValueError(f"No {fit_split} patches are available for normalization fitting")
    samples = int(cfg.get("samples_per_patch", 10000))
    patch_size = int(ctx["config"].get("tiling", {}).get("patch_size", 256))
    unit = str(cfg.get("fit_unit", "patch"))

    def _fov_arrays():
        """Unpadded FOV arrays rebuilt from their raw tiles."""
        by_fov: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in fit_rows:
            by_fov[row["fov_name"]].append(row)
        for fov_rows in by_fov.values():
            tiles = {(int(r["fov_row"]), int(r["fov_col"])): np.load(ctx["output_root"] / r["target_raw_path"]) for r in fov_rows}
            n_rows, n_cols = max(k[0] for k in tiles) + 1, max(k[1] for k in tiles) + 1
            mosaic = np.zeros((n_rows * patch_size, n_cols * patch_size, len(names)), dtype=next(iter(tiles.values())).dtype)
            for (r, c), tile in tiles.items():
                mosaic[r * patch_size : (r + 1) * patch_size, c * patch_size : (c + 1) * patch_size] = tile
            yield mosaic[: int(fov_rows[0]["fov_height"]), : int(fov_rows[0]["fov_width"])]

    def _patch_arrays():
        selected = fit_rows
        fraction = float(cfg.get("fit_patch_fraction", 1.0))
        if fraction < 1.0:
            rng = np.random.default_rng(int(cfg.get("fit_patch_seed", 42)))
            count = max(1, int(len(fit_rows) * fraction))
            selected = [fit_rows[i] for i in rng.choice(len(fit_rows), size=count, replace=False)]
        for row in selected:
            yield np.load(ctx["output_root"] / row["target_raw_path"])

    if unit not in {"patch", "fov"}:
        raise ValueError("normalization.fit_unit must be 'patch' or 'fov'")
    digests = [TDigest() for _ in names]
    n_units = 0
    for array in _fov_arrays() if unit == "fov" else _patch_arrays():
        sampled = ops.stride_sample(array, len(names), samples).astype(np.float32)
        for index, digest in enumerate(digests):
            digest.batch_update(sampled[:, index])
        n_units += 1
    percentile = float(cfg.get("percentile", 99.9))
    return np.asarray([digest.percentile(percentile) for digest in digests], dtype=np.float64), n_units


def run_normalize(ctx: dict[str, Any]) -> dict[str, Any]:
    source = require_file(ctx["output_root"] / "manifests" / "patches_raw.csv", "raw patch manifest")
    rows = read_csv(source)
    names = channels(ctx)
    cfg = ctx["config"].get("normalization", {})
    transform = str(cfg.get("transform", "log1p_quantile")).strip().lower()
    stats_path = ctx["output_root"] / "normalization.json"
    destination = ctx["output_root"] / "manifests" / "patches_normalized.csv"
    if transform in {"identity", "none", "pre_normalized"}:
        write_json(stats_path, {"schema": "heprobench_channel_normalization_v1", "transform": "identity",
                                "channels": {name: {} for name in names}})
        write_csv(destination, [{**row, "target_path": row["target_raw_path"]} for row in rows])
        return stage_report(ctx, "normalize", inputs=[source], outputs=[stats_path, destination],
                            details={"n_normalized_patches": len(rows), "transform": "identity"})
    if transform != "log1p_quantile":
        raise ValueError("normalization.transform must be log1p_quantile or identity")
    if cfg.get("quantiles_file"):
        quantiles, n_fit, origin = _quantiles_from_file(ctx, cfg, names), 0, "file"
    else:
        (quantiles, n_fit), origin = _fit_quantiles(ctx, cfg, rows, names), "fitted"
    output_dtype = str(cfg.get("output_dtype", "preserve_input"))
    output_rows = []
    for row in rows:
        raw_path = ctx["output_root"] / row["target_raw_path"]
        norm_path = ctx["output_root"] / "patches" / "target_norm" / row["fov_name"] / raw_path.name
        norm_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(norm_path, ops.log_normalize(np.load(raw_path), quantiles, output_dtype=output_dtype))
        output_rows.append({**row, "target_path": relative(norm_path, ctx["output_root"])})
    write_json(
        stats_path,
        {
            "schema": "heprobench_channel_normalization_v1",
            "quantile_source": origin if origin == "fitted" else str(cfg["quantiles_file"]),
            "fit_split": cfg.get("fit_split", "train"),
            "fit_unit": cfg.get("fit_unit", "patch"),
            "n_fit_units": n_fit,
            "percentile": float(cfg.get("percentile", 99.9)),
            "samples_per_unit": int(cfg.get("samples_per_patch", 10000)),
            "transform": "uint8(255 * log2(1 + min(x, q) / q))",
            "output_dtype": output_dtype,
            "channels": {name: {"q": float(value)} for name, value in zip(names, quantiles)},
        },
    )
    write_csv(destination, output_rows)
    return stage_report(ctx, "normalize", inputs=[source], outputs=[stats_path, destination],
                        details={"quantile_source": origin, "n_fit_units": n_fit,
                                 "n_normalized_patches": len(output_rows)})


# --------------------------------------------------------------------------- patch QC
def _std_reference(ctx: dict[str, Any], row: dict[str, str], target: np.ndarray, nuclear_index: int, names: list[str]) -> np.ndarray:
    ref = ctx["config"].get("patch_qc", {}).get("std_reference") or {}
    if not ref:
        return target[..., nuclear_index]
    if ref.get("raw_channel_index") is not None:
        raw = np.load(ctx["output_root"] / row["qc_aux_path"])
    else:
        channel = names.index(str(ref.get("channel", names[nuclear_index])))
        raw = np.load(ctx["output_root"] / row["target_raw_path"])[..., [channel]]
    if ref.get("quantile") is None:
        raise ValueError("patch_qc.std_reference requires 'quantile'")
    return ops.log_normalize(raw, [float(ref["quantile"])])[..., 0]


def _channel_stats(ctx: dict[str, Any], rows: list[dict[str, str]], names: list[str]) -> dict[str, Any]:
    """Mean and population SD of each normalized channel and of the H&E RGB values over all pixels of ``rows``.

    Sums of ``x / 255`` and ``(x / 255) ** 2`` are accumulated in float64 per tile and the
    results scaled back by 255. The channel entries (``mean``, ``std``, ``channel_idx``) and
    ``RGB`` are the input statistics read by the methods (``data.channel_stats_path``).
    """
    from PIL import Image

    sum_target, sq_target = np.zeros(len(names)), np.zeros(len(names))
    sum_rgb, sq_rgb = np.zeros(3), np.zeros(3)
    count = 0
    for row in rows:
        target = np.load(ctx["output_root"] / row["target_path"]).astype(np.float64) / 255
        rgb = np.asarray(Image.open(ctx["output_root"] / row["image_path"]).convert("RGB"), dtype=np.float64) / 255
        sum_target += target.sum(axis=(0, 1))
        sq_target += (target ** 2).sum(axis=(0, 1))
        sum_rgb += rgb.sum(axis=(0, 1))
        sq_rgb += (rgb ** 2).sum(axis=(0, 1))
        count += target.shape[0] * target.shape[1]
    if count == 0:
        return {}

    def _moments(total: np.ndarray, squares: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = total / count
        return mean * 255, np.sqrt(np.maximum(squares / count - mean ** 2, 0)) * 255

    mean_t, std_t = _moments(sum_target, sq_target)
    mean_rgb, std_rgb = _moments(sum_rgb, sq_rgb)
    stats: dict[str, Any] = {name: {"mean": float(mean_t[i]), "std": float(std_t[i]), "channel_idx": i}
                             for i, name in enumerate(names)}
    stats["RGB"] = {"mean": mean_rgb.tolist(), "std": std_rgb.tolist()}
    return stats


def run_patch_qc(ctx: dict[str, Any]) -> dict[str, Any]:
    from PIL import Image

    source = require_file(ctx["output_root"] / "manifests" / "patches_normalized.csv", "normalized patch manifest")
    rows = read_csv(source)
    names = channels(ctx)
    cfg = ctx["config"].get("patch_qc", {})
    enabled = bool(cfg.get("enabled", True))
    nuclear_index = names.index(str(cfg.get("nuclear_channel", names[0])))
    std_min = float(cfg.get("nuclear_std_min", 11.0))
    nmi_min = float(cfg.get("robust_nmi_min", 0.03))
    output_rows = []
    for row in rows:
        if not enabled:
            output_rows.append({**row, "nuclear_std": "", "nmi": "", "robust_nmi": "", "pass_nuclear_std": 1,
                                "pass_robust_nmi": 1, "qc_pass": 1})
            continue
        he = np.asarray(Image.open(ctx["output_root"] / row["image_path"]).convert("RGB"))
        target = np.load(ctx["output_root"] / row["target_path"])
        he_reference = 255 - he[..., int(cfg.get("he_inverse_channel", 0))]
        nuclear = target[..., nuclear_index]
        nuclear_std = float(np.std(_std_reference(ctx, row, target, nuclear_index, names)))
        robust = ops.robust_nmi(he_reference, nuclear, sigma=float(cfg.get("gaussian_sigma", 1.5)),
                                bins=int(cfg.get("robust_nmi_bins", 16)),
                                min_foreground=int(cfg.get("min_foreground_pixels", 100)))
        pass_std, pass_nmi = nuclear_std > std_min, robust > nmi_min
        output_rows.append(
            {
                **row,
                "nuclear_std": nuclear_std,
                "nmi": ops.plain_nmi(he_reference, nuclear, int(cfg.get("diagnostic_nmi_bins", 64))),
                "robust_nmi": robust,
                "pass_nuclear_std": int(pass_std),
                "pass_robust_nmi": int(pass_nmi),
                "qc_pass": int(pass_std and pass_nmi),
            }
        )
    qc_path = ctx["output_root"] / "manifests" / "patch_qc.csv"
    write_csv(qc_path, output_rows)
    split_outputs = []
    for split in ops.SPLITS:
        destination = ctx["output_root"] / "splits" / f"{split}.csv"
        write_csv(destination, [r for r in output_rows if r["split"] == split and int(r["qc_pass"]) == 1],
                  output_rows[0].keys() if output_rows else [])
        split_outputs.append(destination)
    stats_path = ctx["output_root"] / "channel_stats.json"
    train_rows = [r for r in output_rows if r["split"] == "train" and int(r["qc_pass"]) == 1]
    write_json(stats_path, _channel_stats(ctx, train_rows, names))
    split_outputs.append(stats_path)
    return stage_report(
        ctx,
        "patch-qc",
        inputs=[source],
        outputs=[qc_path, *split_outputs],
        details={
            "enabled": enabled,
            "n_total": len(rows),
            "n_pass": sum(int(r["qc_pass"]) for r in output_rows),
            "nuclear_channel": names[nuclear_index],
            "std_reference": cfg.get("std_reference") or names[nuclear_index],
            "rule": f"std > {std_min} and robust_nmi > {nmi_min}",
            "channel_stats_tiles": len(train_rows),
        },
    )


def parse_tile_indices(name: str) -> tuple[int, int]:
    """(row, col) from a tile file name ending in ``_RRR_CCC.<ext>``."""
    match = re.search(r"_(\d+)_(\d+)(?:\.[A-Za-z]+)+$", name)
    if match is None:
        raise ValueError(f"Cannot parse tile indices from {name!r}")
    return int(match.group(1)), int(match.group(2))
