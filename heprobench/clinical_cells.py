"""Interpretable cell features of the clinical analyses.

``python -m heprobench cell-features`` measures virtual protein images on H&E cell geometry of
whole-slide patches and writes one slide table per method; ``python -m heprobench
calibrate-gates`` fits the positivity gates on development patches with reference (measured)
protein images.

Geometry, per 256 px patch:

* nuclei: StarDist ``2D_versatile_he`` with its default thresholds on
  ``normalize(rgb, 1, 99.8, axis=(0, 1))``; patches without tissue are not segmented;
* tissue support: the RGB tissue rule (``heprobench.wsi.rgb_tissue``), ``binary_closing`` with
  ``disk(3)``, ``remove_small_holes(64)``, restricted to the inner 224 x 224 frame;
* cell territory: ``expand_labels(nuclei, 5 / mpp)``;
* eligible cell: nucleus centroid in tissue, >= 95% of the territory in the inner frame, >= 50% of
  the territory and >= 10 pixels tissue, no contact with the patch edge.

Measurements per marker: cell value = mean over the tissue pixels of the territory; grid value =
mean over the tissue pixels of ``round(8 / mpp)`` px squares of the inner frame with >= 80% tissue;
pixel histogram over the tissue pixels. Slide features: mean, std, q50 and q90 of the cell and grid
values (and the same from the pixel histogram), the share of units above the frozen virtual cutoff
of a marker (``<unit>__positive_fraction__<marker>``), ``n_cells_detected`` (all StarDist
detections) and ``n_patches``. DAPI is excluded.

Gates (per unit and marker): ``GaussianMixture(2, random_state=20261020, n_init=3,
reg_covar=1e-4)`` on the reference values; reference cutoff = first x >= mu_low on a 20,001-point
grid up to 255 with posterior(high) >= 0.5; reference prevalence p = share above the cutoff;
virtual cutoff = the (1 - p) quantile of the method's values on the same patches. A gate is
eligible when separation >= 1.5, the smaller weight >= 0.01, there are >= 100 reference-positive
and >= 100 reference-negative units and |virtual prevalence - p| <= 0.05.

StarDist/TensorFlow are imported only when nuclei are segmented.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .wsi import rgb_tissue

MARGIN = 16
UNITS = ("pixel", "grid", "cell")


# --------------------------------------------------------------------------- geometry
def tissue_support(rgb: np.ndarray, margin: int = MARGIN) -> tuple[np.ndarray, np.ndarray]:
    """(tissue mask within the inner frame, inner-frame mask)."""
    import warnings

    from skimage.morphology import binary_closing, disk, remove_small_holes

    with warnings.catch_warnings():  # deprecation notices of scikit-image >= 0.26 for these calls
        warnings.simplefilter("ignore", FutureWarning)
        mask = binary_closing(rgb_tissue(rgb), disk(3))
        mask = remove_small_holes(mask, area_threshold=64)
    interior = np.zeros(mask.shape, bool)
    interior[margin:-margin, margin:-margin] = True
    return mask & interior, interior


def load_stardist(name: str = "2D_versatile_he", basedir: str | None = None) -> tuple[Any, Any]:
    try:
        from csbdeep.utils import normalize
        from stardist.models import StarDist2D
    except ImportError as exc:
        raise RuntimeError("Nuclei segmentation requires stardist and tensorflow (pip install stardist tensorflow)") from exc
    model = StarDist2D(None, name=name, basedir=basedir) if basedir else StarDist2D.from_pretrained(name)
    return model, normalize


def segment_nuclei(rgb: np.ndarray, mask: np.ndarray, model: Any, normalize: Any,
                   percentiles: Sequence[float] = (1, 99.8)) -> np.ndarray:
    if not mask.any():
        return np.zeros(rgb.shape[:2], np.int32)
    norm = normalize(rgb, float(percentiles[0]), float(percentiles[1]), axis=(0, 1))
    if not np.isfinite(norm).all():
        raise ValueError("Non-finite StarDist input normalization on a patch with tissue")
    labels, _ = model.predict_instances(norm, show_tile_progress=False)
    return np.asarray(labels, dtype=np.int32)


def cell_geometry(mask: np.ndarray, interior: np.ndarray, nuclei: np.ndarray, mpp: float,
                  expansion_um: float = 5.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(territory labels, eligible cell IDs, tissue pixel count per label)."""
    from skimage.segmentation import expand_labels

    nuclei = np.asarray(nuclei)
    n = int(nuclei.max(initial=0))
    cells = expand_labels(nuclei, distance=expansion_um / mpp)
    full = np.bincount(cells.ravel(), minlength=n + 1)
    observed = np.bincount(cells[interior], minlength=n + 1)
    tissue = np.bincount(cells[mask], minlength=n + 1)
    yy, xx = np.indices(nuclei.shape)
    nc = np.bincount(nuclei.ravel(), minlength=n + 1)
    cx = np.bincount(nuclei.ravel(), weights=xx.ravel(), minlength=n + 1) / np.maximum(nc, 1)
    cy = np.bincount(nuclei.ravel(), weights=yy.ravel(), minlength=n + 1) / np.maximum(nc, 1)
    h, w = nuclei.shape
    at = mask[np.clip(cy.astype(int), 0, h - 1), np.clip(cx.astype(int), 0, w - 1)]
    good = (nc > 0) & (observed >= 0.95 * full) & (tissue >= 0.5 * full) & (tissue >= 10) & at
    good[0] = False
    good[np.unique(np.r_[cells[0], cells[-1], cells[:, 0], cells[:, -1]])] = False
    return cells, np.flatnonzero(good).astype(np.int64), tissue


def aggregate_cells(values: np.ndarray, mask: np.ndarray, cells: np.ndarray, good: np.ndarray,
                    tissue: np.ndarray) -> np.ndarray:
    """Mean over the tissue pixels of each eligible territory, (n_good, C) float32."""
    sums = np.stack([np.bincount(cells[mask], weights=values[:, :, j][mask], minlength=len(tissue))
                     for j in range(values.shape[-1])], 1)
    return (sums[good] / tissue[good, None]).astype(np.float32)


def cell_values(values: np.ndarray, mask: np.ndarray, interior: np.ndarray, nuclei: np.ndarray,
                mpp: float) -> tuple[np.ndarray, dict[str, int], np.ndarray]:
    cells, good, tissue = cell_geometry(mask, interior, nuclei, mpp)
    detected = int(np.asarray(nuclei).max(initial=0))
    return aggregate_cells(values, mask, cells, good, tissue), {"detected": detected, "eligible": int(good.size)}, cells


def grid_values(values: np.ndarray, mask: np.ndarray, mpp: float, grid_um: float = 8.0,
                min_tissue_fraction: float = 0.8, margin: int = MARGIN) -> tuple[np.ndarray, int]:
    g = max(1, int(round(grid_um / mpp)))
    a = values[margin:-margin, margin:-margin]
    m = mask[margin:-margin, margin:-margin]
    nh, nw = m.shape[0] // g, m.shape[1] // g
    a, m = a[: nh * g, : nw * g], m[: nh * g, : nw * g]
    counts = m.reshape(nh, g, nw, g).sum((1, 3))
    sums = (a * m[..., None]).reshape(nh, g, nw, g, values.shape[-1]).sum((1, 3), dtype=np.float64)
    keep = counts >= min_tissue_fraction * g * g
    return (sums[keep] / counts[keep, None]).astype(np.float32), g


def pixel_histogram(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """(C, 256) counts of the 8-bit values over the tissue pixels."""
    return np.stack([np.bincount(np.asarray(values[:, :, z][mask], dtype=np.int64), minlength=256)[:256]
                     for z in range(values.shape[-1])])


# --------------------------------------------------------------------------- slide table
def _stats(prefix: str, matrix: np.ndarray, channels: Sequence[str], row: dict[str, Any], exclude: set[str]) -> None:
    for z, marker in enumerate(channels):
        if marker in exclude:
            continue
        x = matrix[:, z] if len(matrix) else np.empty(0)
        for name, fn in (("mean", np.mean), ("std", np.std), ("q50", lambda v: np.quantile(v, 0.5)),
                         ("q90", lambda v: np.quantile(v, 0.9))):
            row[f"{prefix}__{name}__{marker}"] = float(fn(x)) if len(x) else None


def _pixel_stats(hist: np.ndarray, channels: Sequence[str], row: dict[str, Any], exclude: set[str]) -> None:
    xs = np.arange(256)
    for z, marker in enumerate(channels):
        if marker in exclude:
            continue
        n = int(hist[z].sum())
        mean = float((hist[z] * xs).sum() / n) if n else None
        var = float((hist[z] * xs ** 2).sum() / n - mean ** 2) if n else None
        cumulative = hist[z].cumsum()
        row[f"pixel__mean__{marker}"] = mean
        row[f"pixel__std__{marker}"] = float(np.sqrt(max(0.0, var))) if var is not None else None
        row[f"pixel__q50__{marker}"] = float(np.searchsorted(cumulative, n * 0.5)) if n else None
        row[f"pixel__q90__{marker}"] = float(np.searchsorted(cumulative, n * 0.9)) if n else None


def slide_feature_row(*, slide: str, patient: str, channels: Sequence[str], cells: np.ndarray, grid: np.ndarray,
                      hist: np.ndarray | None, n_patches: int, n_cells_detected: int, tissue_pixels: int,
                      tissue_area_mm2: float, mpp_x: float, mpp_y: float,
                      gates: dict[tuple[str, str], dict[str, Any]] | None = None,
                      exclude: Iterable[str] = ("DAPI",), cohort: str | None = None) -> dict[str, Any]:
    exclude = set(exclude)
    row: dict[str, Any] = {"cohort": cohort, "slide": slide, "patient": patient, "n_patches": n_patches,
                           "mpp_x": mpp_x, "mpp_y": mpp_y, "n_cells_detected": n_cells_detected,
                           "n_cells_eligible": int(len(cells)), "tissue_pixels": tissue_pixels,
                           "tissue_area_mm2": tissue_area_mm2}
    if hist is not None:
        _pixel_stats(hist, channels, row, exclude)
    _stats("grid", grid, channels, row, exclude)
    _stats("cell", cells, channels, row, exclude)
    if gates:
        for unit, matrix in (("pixel", None), ("grid", grid), ("cell", cells)):
            if unit == "pixel" and hist is None:
                continue
            for z, marker in enumerate(channels):
                if marker in exclude:
                    continue
                gate = gates.get((unit, marker))
                value = None
                if gate and gate.get("eligible") and gate.get("virtual_quantile_cutoff") is not None:
                    cut = float(gate["virtual_quantile_cutoff"])
                    if unit == "pixel":
                        den, pos = int(hist[z].sum()), int(hist[z, np.arange(256) > cut].sum())
                    else:
                        den, pos = len(matrix), int((matrix[:, z] > cut).sum())
                    value = pos / den if den else None
                    if unit == "cell":
                        row[f"cell__positive_density__{marker}"] = pos / tissue_area_mm2 if den and tissue_area_mm2 else None
                row[f"{unit}__positive_fraction__{marker}"] = value
    return row


# --------------------------------------------------------------------------- gates
def fit_gate(reference: np.ndarray, virtual: np.ndarray, *, seed: int = 20261020, n_init: int = 3,
             reg_covar: float = 1e-4, upper: float = 255.0, grid_points: int = 20001,
             separation_min: float = 1.5, weight_min: float = 0.01) -> dict[str, Any]:
    """Two-component GMM gate on the reference values and the matched virtual cutoff."""
    from sklearn.mixture import GaussianMixture

    gt = np.asarray(reference, dtype=np.float64)
    v = np.asarray(virtual, dtype=np.float64)
    g = GaussianMixture(2, random_state=seed, n_init=n_init, reg_covar=reg_covar).fit(gt[:, None])
    lo, hi = np.argsort(g.means_.ravel())
    mu, sd = g.means_.ravel(), np.sqrt(g.covariances_.ravel())
    sep = float((mu[hi] - mu[lo]) / np.sqrt((sd[hi] ** 2 + sd[lo] ** 2) / 2))
    xs = np.linspace(mu[lo], upper, grid_points)
    prob = g.predict_proba(xs[:, None])[:, hi]
    idx = np.flatnonzero((xs >= mu[lo]) & (prob >= 0.5))
    cut = float(xs[idx[0]]) if len(idx) else None
    valid = cut is not None and sep >= separation_min and g.weights_.min() >= weight_min
    frac = float((gt > cut).mean()) if cut is not None else None
    vcut = float(np.quantile(v, 1 - frac)) if valid and frac is not None and 0 < frac < 1 else None
    return {"n": int(len(gt)), "means": mu.tolist(), "stds": sd.tolist(), "weights": g.weights_.tolist(),
            "separation": sep, "gt_monotone_cutoff": cut, "gt_positive_fraction": frac,
            "virtual_quantile_cutoff": vcut, "eligible": bool(valid and vcut is not None)}


def review_gate(gate: dict[str, Any], reference: np.ndarray, virtual: np.ndarray, *, min_positive: int = 100,
                min_negative: int = 100, max_prevalence_difference: float = 0.05) -> dict[str, Any]:
    gate = dict(gate)
    gt, v = np.asarray(reference), np.asarray(virtual)
    cut, vcut = gate["gt_monotone_cutoff"], gate["virtual_quantile_cutoff"]
    gate["n_gt_positive"] = int((gt > cut).sum()) if cut is not None else 0
    gate["n_gt_negative"] = int(len(gt) - gate["n_gt_positive"])
    vfrac = float((v > vcut).mean()) if vcut is not None else None
    gate["development_virtual_positive_fraction"] = vfrac
    gate["virtual_gt_prevalence_difference"] = vfrac - gate["gt_positive_fraction"] if vfrac is not None else None
    gate["eligible"] = bool(gate["eligible"] and gate["n_gt_positive"] >= min_positive
                            and gate["n_gt_negative"] >= min_negative
                            and abs(gate["virtual_gt_prevalence_difference"]) <= max_prevalence_difference)
    return gate


def fit_gates(arrays: dict[str, tuple[np.ndarray, np.ndarray]], channels: Sequence[str], *,
              exclude: Iterable[str] = ("DAPI",), gmm: dict[str, Any] | None = None,
              eligibility: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Gates for every unit in ``arrays`` ({unit: (reference (N, C), virtual (N, C))}) and marker."""
    exclude, gmm, eligibility = set(exclude), dict(gmm or {}), dict(eligibility or {})
    review_keys = {"min_positive", "min_negative", "max_prevalence_difference"}
    out = []
    for unit, (reference, virtual) in arrays.items():
        for j, marker in enumerate(channels):
            if marker in exclude:
                continue
            gate = fit_gate(reference[:, j], virtual[:, j], **gmm,
                            **{k: v for k, v in eligibility.items() if k not in review_keys})
            gate = review_gate(gate, reference[:, j], virtual[:, j], **{k: v for k, v in eligibility.items() if k in review_keys})
            out.append({"unit": unit, "marker": marker, **gate})
    return out


def select_development_patches(rows: Sequence[dict[str, str]], *, group_column: str = "case_name",
                               per_group: int = 16, sort_column: str = "image_path") -> list[dict[str, str]]:
    """``per_group`` evenly spaced patches (sorted by ``sort_column``) from every group, groups sorted."""
    groups: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault(str(row[group_column]), []).append(row)
    selected = []
    for name in sorted(groups):
        members = sorted(groups[name], key=lambda r: r[sort_column])
        ids = np.linspace(0, len(members) - 1, min(per_group, len(members))).round().astype(int)
        selected.extend(members[i] for i in ids)
    return selected


# --------------------------------------------------------------------------- commands
def _load_json_config(config_path: str | Path, overrides: list[str] | None, schema: str) -> tuple[dict[str, Any], Path]:
    from .experiment import parse_overrides, set_dotted

    source = Path(config_path).expanduser().resolve()
    config = json.loads(source.read_text(encoding="utf-8"))
    for key, value in parse_overrides(overrides):
        set_dotted(config, key, value)
    if config.get("schema_version") != schema:
        raise ValueError(f"Expected schema_version={schema!r} in {source}")
    return config, source.parent


def _resolve(value: str | Path, base: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def _rgb(path: Path) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"))


class _Nuclei:
    """Nuclei per patch: StarDist, or label images from ``<dir>/<slide>/<patch_id>.npy``."""

    def __init__(self, cfg: dict[str, Any], base: Path):
        self.source = str(cfg.get("source", "stardist"))
        self.dir = _resolve(cfg["labels_dir"], base) if self.source == "labels_dir" else None
        self.percentiles = cfg.get("normalize_percentiles", [1, 99.8])
        self.model = self.normalize = None
        if self.source == "stardist":
            self.model, self.normalize = load_stardist(cfg.get("model", "2D_versatile_he"), cfg.get("basedir"))
        elif self.source != "labels_dir":
            raise ValueError("nuclei.source must be 'stardist' or 'labels_dir'")

    def __call__(self, rgb: np.ndarray, mask: np.ndarray, slide: str, patch_id: str) -> np.ndarray:
        if self.dir is not None:
            return np.load(self.dir / slide / f"{patch_id}.npy").astype(np.int32)
        return segment_nuclei(rgb, mask, self.model, self.normalize, self.percentiles)


def _prediction_reader(path: Path) -> tuple[Any, list[str], dict[str, int]]:
    import h5py

    handle = h5py.File(path, "r")
    data = handle["data"] if "data" in handle else handle

    def _strings(values: Any) -> list[str]:
        return [v.decode() if isinstance(v, bytes) else str(v) for v in values[()]]

    channels = _strings(data["channel_names"])
    ids = {Path(p).stem: k for k, p in enumerate(_strings(data["image_paths"]))}
    return handle, channels, ids


def run_cell_features(config_path: str | Path, *, overrides: list[str] | None = None, dry_run: bool = False) -> dict[str, Any]:
    """Slide tables of interpretable features for every method in ``predictions``.

    Config keys: ``patches_dir`` (output of ``wsi-patches``), ``slides`` (optional list),
    ``predictions`` ({method: dir of <slide>.h5 with data/pred, data/image_paths, data/channel_names}),
    ``gates`` ({method: gates JSON}, optional), ``nuclei`` ({"source": "stardist"} or
    {"source": "labels_dir", "labels_dir": ...}), ``output_dir``, ``exclude_markers``, ``cohort``.
    """
    import h5py

    config, base = _load_json_config(config_path, overrides, "heprobench_cell_features_v1")
    patches_dir = _resolve(config["patches_dir"], base)
    out_dir = _resolve(config["output_dir"], base)
    slides = config.get("slides") or sorted(p.parent.name for p in patches_dir.glob("*/manifest.json"))
    methods = {name: _resolve(path, base) for name, path in config["predictions"].items()}
    plan = {"schema": "heprobench_cell_features_v1", "n_slides": len(slides), "methods": sorted(methods),
            "output_dir": str(out_dir), "nuclei": config.get("nuclei", {"source": "stardist"})}
    if dry_run:
        return plan
    exclude = list(config.get("exclude_markers", ["DAPI"]))
    expansion = float(config.get("cell_expansion_um", 5.0))
    patient_len = int(config.get("patient_id_length", 12))
    gates = {}
    for name, path in (config.get("gates") or {}).items():
        gates[name] = {(g["unit"], g["marker"]): g for g in json.loads(_resolve(path, base).read_text(encoding="utf-8"))}
    nuclei = _Nuclei(config.get("nuclei", {"source": "stardist"}), base)
    geometry_dir = out_dir / "geometry"
    geometry_dir.mkdir(parents=True, exist_ok=True)
    rows: dict[str, list[dict[str, Any]]] = {name: [] for name in methods}
    for slide in slides:
        manifest = json.loads((patches_dir / slide / "manifest.json").read_text(encoding="utf-8"))
        records = manifest["patches"]
        geometry = []
        for record in records:
            rgb = _rgb(patches_dir / slide / record["filename"])
            mask, interior = tissue_support(rgb)
            labels = nuclei(rgb, mask, slide, record["patch_id"])
            mpp = (float(record["actual_mpp_x"]) + float(record["actual_mpp_y"])) / 2
            cells, good, tissue = cell_geometry(mask, interior, labels, mpp, expansion)
            geometry.append({"record": record, "mask": mask, "cells": cells, "good": good, "tissue": tissue, "mpp": mpp,
                             "detected": int(labels.max(initial=0))})
        with h5py.File(geometry_dir / f"{slide}.h5", "w") as h:
            h.create_dataset("patch_ids", data=np.array([g["record"]["patch_id"] for g in geometry], dtype=object),
                             dtype=h5py.string_dtype())
            if geometry:
                h.create_dataset("cells", data=np.stack([g["cells"] for g in geometry]).astype(np.uint32), compression="lzf")
                h.create_dataset("mask", data=np.stack([g["mask"] for g in geometry]).astype(np.uint8), compression="lzf")
            good_ids = np.empty(len(geometry), dtype=object)
            good_ids[:] = [g["good"].astype(np.uint32) for g in geometry]
            h.create_dataset("good_ids", data=good_ids, dtype=h5py.vlen_dtype(np.dtype("uint32")))
            h.create_dataset("detected", data=np.array([g["detected"] for g in geometry], dtype=np.int64))
        tissue_pixels = int(sum(g["mask"].sum() for g in geometry))
        area = float(sum(g["mask"].sum() * float(g["record"]["actual_mpp_x"]) * float(g["record"]["actual_mpp_y"]) / 1e6
                         for g in geometry))
        mpp_x = float(np.mean([float(g["record"]["actual_mpp_x"]) for g in geometry])) if geometry else None
        mpp_y = float(np.mean([float(g["record"]["actual_mpp_y"]) for g in geometry])) if geometry else None
        for name, pred_dir in methods.items():
            handle, channels, index = _prediction_reader(pred_dir / f"{slide}.h5")
            try:
                pred = (handle["data"] if "data" in handle else handle)["pred"]
                cell_parts, grid_parts = [], []
                hist = np.zeros((len(channels), 256), np.int64)
                integer = np.issubdtype(pred.dtype, np.integer)
                for g in geometry:
                    pid = g["record"]["patch_id"]
                    if pid not in index:
                        raise ValueError(f"{name}: patch {pid} of {slide} has no prediction")
                    v = np.asarray(pred[index[pid]])
                    cell_parts.append(aggregate_cells(v, g["mask"], g["cells"], g["good"], g["tissue"]))
                    grid_parts.append(grid_values(v, g["mask"], g["mpp"])[0])
                    if integer:
                        hist += pixel_histogram(v, g["mask"])
            finally:
                handle.close()
            empty = np.empty((0, len(channels)), np.float32)
            rows[name].append(slide_feature_row(
                slide=slide, patient=slide[:patient_len], channels=channels,
                cells=np.concatenate(cell_parts) if cell_parts else empty,
                grid=np.concatenate(grid_parts) if grid_parts else empty,
                hist=hist if integer else None, n_patches=len(geometry),
                n_cells_detected=int(sum(g["detected"] for g in geometry)), tissue_pixels=tissue_pixels,
                tissue_area_mm2=area, mpp_x=mpp_x, mpp_y=mpp_y, gates=gates.get(name), exclude=exclude,
                cohort=config.get("cohort")))
    outputs = {}
    for name, table in rows.items():
        path = out_dir / name / "slide_features.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        fields: list[str] = []
        for row in table:
            fields.extend(k for k in row if k not in fields)
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(table)
        outputs[name] = str(path)
    return {**plan, "tables": outputs}


def _development_arrays(config: dict[str, Any], base: Path, nuclei: _Nuclei, channels: Sequence[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Reference and virtual values of every unit on the development patches."""
    import h5py

    mpp = float(config.get("mpp", 0.345))
    rng = np.random.default_rng(int(config.get("pixel_sampling_seed", 20261020)))
    pixels_per_patch = int(config.get("pixels_per_patch", 512))
    units = list(config.get("units", list(UNITS)))
    parts: dict[str, list[np.ndarray]] = {f"{u}_{k}": [] for u in units for k in ("gt", "virtual")}
    with h5py.File(_resolve(config["development_patches"], base), "r") as src, \
            h5py.File(_resolve(config["development_predictions"], base), "r") as pred:
        if "data" in pred:
            stems = [Path(p.decode() if isinstance(p, bytes) else str(p)).stem for p in pred["data/image_paths"][()]]
            lookup = {s: k for k, s in enumerate(stems)}
        for key in sorted(src, key=int):
            rgb = src[key]["he"][()]
            gt = src[key]["gt"][()]
            if gt.shape[0] == len(channels) and gt.shape[-1] != len(channels):
                gt = np.transpose(gt, (1, 2, 0))
            if "data" in pred:
                record = json.loads(src[key].attrs["source_record"])
                virtual = pred["data/pred"][lookup[Path(record["image_path"]).stem]]
            else:
                virtual = pred[key][()]
            mask, interior = tissue_support(rgb)
            labels = nuclei(rgb, mask, "development", key)
            positions = np.flatnonzero(mask)
            positions = rng.choice(positions, min(len(positions), pixels_per_patch), replace=False)
            for name, v in (("gt", gt), ("virtual", virtual)):
                if "pixel" in units:
                    parts[f"pixel_{name}"].append(v.reshape(-1, v.shape[-1])[positions])
                if "grid" in units:
                    parts[f"grid_{name}"].append(grid_values(v, mask, mpp)[0])
                if "cell" in units:
                    parts[f"cell_{name}"].append(cell_values(v, mask, interior, labels, mpp)[0])
    return {u: (np.concatenate(parts[f"{u}_gt"]).astype(np.float64), np.concatenate(parts[f"{u}_virtual"]).astype(np.float64))
            for u in units}


def pack_development_patches(split_csv: Path, data_root: Path, destination: Path, *, group_column: str = "case_name",
                             per_group: int = 16) -> int:
    """Write ``development_patches.h5`` (groups ``0..N-1`` with ``he`` and ``gt``) from a split CSV."""
    import h5py

    with split_csv.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    selected = select_development_patches(rows, group_column=group_column, per_group=per_group)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(destination, "w") as h:
        h.attrs["selection"] = f"{per_group} evenly spaced filename-sorted patches per {group_column}"
        for i, row in enumerate(selected):
            group = h.create_group(str(i))
            group.create_dataset("he", data=_rgb(data_root / row["image_path"]), compression="gzip")
            group.create_dataset("gt", data=np.load(data_root / row["target_path"]), compression="gzip")
            group.attrs["source_record"] = json.dumps(row)
    return len(selected)


def run_calibrate_gates(config_path: str | Path, *, overrides: list[str] | None = None, dry_run: bool = False) -> dict[str, Any]:
    """Fit positivity gates of one method on development patches.

    Config keys: ``channels``; ``development_patches`` (HDF5 with groups ``he``/``gt``; built from
    ``development`` = {split_csv, data_root, group_column, per_group} when missing);
    ``development_predictions`` (HDF5 with one dataset per group key, or ``data/pred`` +
    ``data/image_paths``); ``nuclei``; ``mpp`` (0.345); ``units``; ``gmm``; ``eligibility``; ``output``.
    """
    config, base = _load_json_config(config_path, overrides, "heprobench_gate_calibration_v1")
    channels = list(config["channels"])
    output = _resolve(config["output"], base)
    plan = {"schema": "heprobench_gate_calibration_v1", "channels": channels, "output": str(output),
            "units": list(config.get("units", list(UNITS))), "mpp": float(config.get("mpp", 0.345))}
    if dry_run:
        return plan
    patches = _resolve(config["development_patches"], base)
    if not patches.is_file():
        dev = config["development"]
        pack_development_patches(_resolve(dev["split_csv"], base), _resolve(dev["data_root"], base), patches,
                                 group_column=dev.get("group_column", "case_name"), per_group=int(dev.get("per_group", 16)))
    nuclei = _Nuclei(config.get("nuclei", {"source": "stardist"}), base)
    arrays = _development_arrays(config, base, nuclei, channels)
    gmm = {"seed": 20261020, "n_init": 3, "reg_covar": 1e-4, **config.get("gmm", {})}
    gates = fit_gates(arrays, channels, exclude=config.get("exclude_markers", ["DAPI"]), gmm=gmm,
                      eligibility=config.get("eligibility"))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(gates, indent=2, allow_nan=False), encoding="utf-8")
    return {**plan, "n_gates": len(gates),
            "eligible": {u: [g["marker"] for g in gates if g["unit"] == u and g["eligible"]] for u in plan["units"]}}
