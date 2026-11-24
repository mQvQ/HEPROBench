"""Whole-slide H&E patches for the TCGA clinical analyses (``python -m heprobench wsi-patches``).

Per slide:

* MPP from the OpenSlide header (``openslide.mpp-x`` and ``openslide.mpp-y``, both required);
  slides without MPP or with ``|mpp_x / mpp_y - 1| >= 0.005`` are excluded.
* Patch centres either from a non-overlapping grid of ``grid_um`` (128 um) cells from the slide
  origin, keeping cells that are at least 50% tissue on a ``thumbnail_um`` (~8 um/px) BILINEAR
  thumbnail and sampling ``n_patches`` (512) of them without replacement with
  ``np.random.default_rng(int(sha256(slide_id)[:16], 16))`` (all cells if fewer), or from a table
  of supplied centres.
* Each patch is read at the coarsest pyramid level with MPP <= ``target_mpp`` (0.5 um/px), with a
  read size of ``round(256 * target_mpp / (mpp * downsample))`` and origin
  ``round(centre - span / 2)``, resized to 256 px with Pillow BICUBIC and written as JPEG quality 95.
  No stain normalization is applied.

A tissue pixel is ``max(RGB) - min(RGB) > 12`` and ``15 < mean(RGB) < 240``.
OpenSlide is imported only when slides are opened.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

SCHEMA_VERSION = "heprobench_wsi_patches_v1"
DEFAULTS: dict[str, Any] = {
    "target_mpp": 0.5,
    "patch_size": 256,
    "n_patches": 512,
    "grid_um": 128.0,
    "thumbnail_um": 8.0,
    "tissue_fraction_min": 0.5,
    "isotropy_tolerance": 0.005,
    "jpeg_quality": 95,
    "min_patches_per_slide": 1,
    "patient_id_length": 12,
}


def rgb_tissue(rgb: np.ndarray) -> np.ndarray:
    """Tissue pixels of an RGB image: ``max - min > 12`` and ``15 < mean < 240``."""
    x = np.asarray(rgb)[..., :3].astype(np.int16)
    mean = x.mean(2)
    return (x.max(2) - x.min(2) > 12) & (mean > 15) & (mean < 240)


def slide_mpp(properties: dict[str, Any]) -> tuple[float, float] | None:
    """(mpp_x, mpp_y) from the OpenSlide header, or None if either value is missing."""
    try:
        mx, my = float(properties["openslide.mpp-x"]), float(properties["openslide.mpp-y"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (np.isfinite(mx) and np.isfinite(my)) or mx <= 0 or my <= 0:
        return None
    return mx, my


def is_isotropic(mx: float, my: float, tolerance: float = 0.005) -> bool:
    return abs(mx / my - 1) < tolerance


def slide_seed(slide_id: str) -> int:
    return int(hashlib.sha256(str(slide_id).encode()).hexdigest()[:16], 16)


def cut_geometry(level_downsamples: Sequence[float], dimensions: tuple[int, int], mx: float, my: float,
                 cx: float, cy: float, target: float = 0.5, size: int = 256) -> dict[str, Any]:
    """Pyramid level, level-0 origin and read size of one patch centred at (cx, cy)."""
    levels = [i for i, ds in enumerate(level_downsamples) if mx * ds <= target + 1e-9 and my * ds <= target + 1e-9]
    level = max(levels) if levels else 0
    ds = float(level_downsamples[level])
    w = max(1, round(size * target / (mx * ds)))
    h = max(1, round(size * target / (my * ds)))
    x, y = round(cx - w * ds / 2), round(cy - h * ds / 2)
    width, height = dimensions
    return dict(x_l0=x, y_l0=y, level=level, level_downsample=ds, read_width=w, read_height=h,
                actual_mpp_x=w * ds * mx / size, actual_mpp_y=h * ds * my / size,
                upscaling=mx * ds > target or my * ds > target,
                out_of_bounds=x < 0 or y < 0 or x + w * ds > width or y + h * ds > height)


def thumbnail(slide: Any, mx: float, thumbnail_um: float = 8.0) -> np.ndarray:
    """RGB thumbnail at ~``thumbnail_um`` um/px (best pyramid level, then Pillow BILINEAR)."""
    from PIL import Image

    level = slide.get_best_level_for_downsample(thumbnail_um / mx)
    ds = float(slide.level_downsamples[level])
    image = np.asarray(slide.read_region((0, 0), level, slide.level_dimensions[level]).convert("RGB"))
    scale = thumbnail_um / (mx * ds)
    size = (max(1, round(image.shape[1] / scale)), max(1, round(image.shape[0] / scale)))
    return np.asarray(Image.fromarray(image).resize(size, Image.Resampling.BILINEAR))


def tissue_grid_cells(tissue: np.ndarray, dimensions: tuple[int, int], mx: float, my: float,
                      grid_um: float = 128.0, thumbnail_um: float = 8.0, fraction_min: float = 0.5) -> list[tuple[int, int]]:
    """(row, col) of the grid cells whose thumbnail block is at least ``fraction_min`` tissue."""
    gx, gy = grid_um / mx, grid_um / my
    cells = int(grid_um / thumbnail_um)
    width, height = dimensions
    out = []
    for r in range(int(height // gy)):
        for c in range(int(width // gx)):
            block = tissue[r * cells : (r + 1) * cells, c * cells : (c + 1) * cells]
            if block.size and block.mean() >= fraction_min:
                out.append((r, c))
    return out


def sample_cells(cells: Sequence[tuple[int, int]], slide_id: str, n: int = 512) -> list[tuple[int, int]]:
    """``n`` cells without replacement (all if fewer), in grid order, seeded by the slide ID."""
    if not cells:
        return []
    rng = np.random.default_rng(slide_seed(slide_id))
    return [cells[i] for i in sorted(rng.choice(len(cells), size=min(n, len(cells)), replace=False))]


def grid_centres(picked: Iterable[tuple[int, int]], mx: float, my: float, grid_um: float = 128.0) -> list[dict[str, Any]]:
    gx, gy = grid_um / mx, grid_um / my
    return [{"patch_id": f"{r}_{c}", "row": r, "col": c, "center_x": (c + 0.5) * gx, "center_y": (r + 0.5) * gy}
            for r, c in picked]


def extract_slide(slide: Any, slide_id: str, out_dir: Path, cfg: dict[str, Any],
                  centres: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Write the patches of one opened slide and return its record."""
    from PIL import Image

    cfg = {**DEFAULTS, **cfg}
    record: dict[str, Any] = {"slide": slide_id, "patient": slide_id[: int(cfg["patient_id_length"])]}
    mpp = slide_mpp(dict(slide.properties))
    if mpp is None:
        return {**record, "state": "excluded", "reason": "missing native MPP", "n_patches": 0}
    mx, my = mpp
    record.update(mpp_x=mx, mpp_y=my)
    if not is_isotropic(mx, my, float(cfg["isotropy_tolerance"])):
        return {**record, "state": "excluded", "reason": "anisotropic MPP", "n_patches": 0}
    dims = tuple(int(v) for v in slide.dimensions)
    if centres is None:
        tissue = rgb_tissue(thumbnail(slide, mx, float(cfg["thumbnail_um"])))
        cells = tissue_grid_cells(tissue, dims, mx, my, float(cfg["grid_um"]), float(cfg["thumbnail_um"]),
                                  float(cfg["tissue_fraction_min"]))
        record["tissue_cells"] = len(cells)
        centres = grid_centres(sample_cells(cells, slide_id, int(cfg["n_patches"])), mx, my, float(cfg["grid_um"]))
        record["centre_source"] = "tissue_grid"
    else:
        record["centre_source"] = "file"
    slide_dir = out_dir / slide_id
    slide_dir.mkdir(parents=True, exist_ok=True)
    patches, excluded = [], 0
    size, target = int(cfg["patch_size"]), float(cfg["target_mpp"])
    for centre in centres:
        g = cut_geometry(slide.level_downsamples, dims, mx, my, float(centre["center_x"]), float(centre["center_y"]), target, size)
        if g["out_of_bounds"]:
            excluded += 1
            continue
        image = slide.read_region((g["x_l0"], g["y_l0"]), g["level"], (g["read_width"], g["read_height"])).convert("RGB")
        if image.size != (size, size):
            image = image.resize((size, size), Image.Resampling.BICUBIC)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=int(cfg["jpeg_quality"]))
        name = f"{centre['patch_id']}.jpeg"
        (slide_dir / name).write_bytes(buffer.getvalue())
        patches.append({"patch_id": str(centre["patch_id"]), "filename": name,
                        "sha256": hashlib.sha256(buffer.getvalue()).hexdigest(),
                        "center_x": float(centre["center_x"]), "center_y": float(centre["center_y"]),
                        "row": centre.get("row", ""), "col": centre.get("col", ""),
                        "tissue_fraction": float(rgb_tissue(np.asarray(image)).mean()), **g})
    state = "complete" if len(patches) >= int(cfg["min_patches_per_slide"]) else "excluded"
    manifest = {"schema": SCHEMA_VERSION, "slide": slide_id, "target_mpp": target, "patch_size": size,
                "settings": {k: cfg[k] for k in DEFAULTS}, "patches": patches}
    (slide_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    record.update(state=state, n_patches=len(patches), out_of_bounds_excluded=excluded)
    if state == "excluded":
        record["reason"] = "too few patches"
    return record


def _read_table(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def run_wsi_patches(config_path: str | Path, *, overrides: list[str] | None = None, dry_run: bool = False) -> dict[str, Any]:
    """Run the ``wsi-patches`` command from a JSON config.

    Keys: ``slides`` (CSV with ``slide`` and ``path``), ``output_dir``, optional ``centres`` (CSV with
    ``slide, patch_id, center_x, center_y`` in level-0 pixels) and the settings in ``DEFAULTS``.
    Relative paths are resolved against the config directory.
    """
    from .experiment import parse_overrides, set_dotted

    source = Path(config_path).expanduser().resolve()
    config = json.loads(source.read_text(encoding="utf-8"))
    for key, value in parse_overrides(overrides):
        set_dotted(config, key, value)
    if config.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Expected schema_version={SCHEMA_VERSION!r} in {source}")

    def _path(value: str) -> Path:
        path = Path(value).expanduser()
        return path if path.is_absolute() else (source.parent / path).resolve()

    slides_path = _path(config["slides"])
    out_dir = _path(config["output_dir"])
    if dry_run and not slides_path.is_file():
        return {"schema": SCHEMA_VERSION, "slides": str(slides_path), "n_slides": None, "output_dir": str(out_dir),
                "centre_source": "file" if config.get("centres") else "tissue_grid",
                "settings": {k: config.get(k, v) for k, v in DEFAULTS.items()}}
    slides = _read_table(slides_path)
    centres_by_slide: dict[str, list[dict[str, Any]]] | None = None
    if config.get("centres"):
        centres_by_slide = {}
        for row in _read_table(_path(config["centres"])):
            centres_by_slide.setdefault(row["slide"], []).append(row)
    plan = {"schema": SCHEMA_VERSION, "n_slides": len(slides), "output_dir": str(out_dir),
            "centre_source": "file" if centres_by_slide is not None else "tissue_grid",
            "settings": {k: config.get(k, v) for k, v in DEFAULTS.items()}}
    if dry_run:
        return plan
    try:
        import openslide
    except ImportError as exc:
        raise RuntimeError("wsi-patches requires openslide-python (pip install openslide-python openslide-bin)") from exc
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = {k: config.get(k, v) for k, v in DEFAULTS.items()}
    records = []
    for row in slides:
        slide_id = row["slide"]
        if centres_by_slide is not None and slide_id not in centres_by_slide:
            records.append({"slide": slide_id, "state": "excluded", "reason": "no supplied centres", "n_patches": 0})
            continue
        with openslide.OpenSlide(str(_path(row["path"]))) as slide:
            records.append(extract_slide(slide, slide_id, out_dir, settings,
                                         None if centres_by_slide is None else centres_by_slide[slide_id]))
    fields = ["slide", "patient", "state", "reason", "n_patches", "tissue_cells", "out_of_bounds_excluded",
              "mpp_x", "mpp_y", "centre_source"]
    with (out_dir / "slides.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    with (out_dir / "patches.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["slide_name", "patch_id", "row", "col", "split", "image_path"])
        for record in records:
            if record.get("state") != "complete":
                continue
            manifest = json.loads((out_dir / record["slide"] / "manifest.json").read_text(encoding="utf-8"))
            for k, patch in enumerate(manifest["patches"]):
                writer.writerow([record["slide"], patch["patch_id"], patch["row"] if patch["row"] != "" else k,
                                 patch["col"] if patch["col"] != "" else 0, "test",
                                 f"{record['slide']}/{patch['filename']}"])
    return {**plan, "n_complete": sum(r.get("state") == "complete" for r in records),
            "n_excluded": sum(r.get("state") == "excluded" for r in records)}
