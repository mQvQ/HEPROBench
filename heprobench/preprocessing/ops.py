"""Array operations of the multiplex preprocessing stages.

Each function implements one step of the benchmark preprocessing on in-memory
arrays, so the stage code only handles files and the steps can be tested on
synthetic data.
"""
from __future__ import annotations

import math
import re
from typing import Any, Iterable, Sequence

import numpy as np

SPLITS = ("train", "valid", "test")


# --------------------------------------------------------------------------- split
def group_key(value: str, pattern: str | None = None) -> str:
    """Grouping key of one sample: the first capturing group of ``pattern`` (or the whole value)."""
    text = str(value).strip()
    if not pattern:
        return text
    match = re.search(pattern, text)
    if match is None:
        raise ValueError(f"split.group_pattern {pattern!r} does not match {text!r}")
    return match.group(1) if match.groups() else match.group(0)


def assign_group_splits(
    groups: Sequence[str],
    *,
    ratios: dict[str, float] | None = None,
    seed: int = 42,
    order: str = "first_appearance",
) -> dict[str, str]:
    """Seeded group-level train/valid/test assignment.

    The unique groups (in order of first appearance, or sorted) are shuffled
    with ``numpy.random.RandomState(seed)`` (``np.random.seed(seed);
    np.random.shuffle``) and cut at ``int(n * train)`` and ``int(n * (train +
    valid))``.
    """
    ratios = ratios or {"train": 0.7, "valid": 0.1, "test": 0.2}
    train, valid = float(ratios["train"]), float(ratios["valid"])
    if not math.isclose(train + valid + float(ratios.get("test", 1 - train - valid)), 1.0, abs_tol=1e-8):
        raise ValueError("split ratios must sum to 1")
    unique = list(dict.fromkeys(str(group) for group in groups))
    if order == "sorted":
        unique = sorted(unique)
    elif order != "first_appearance":
        raise ValueError("split.group_order must be 'first_appearance' or 'sorted'")
    shuffled = np.asarray(unique, dtype=object)
    np.random.RandomState(int(seed)).shuffle(shuffled)
    n = len(shuffled)
    first, second = int(n * train), int(n * (train + valid))
    return {
        str(group): "train" if index < first else "valid" if index < second else "test"
        for index, group in enumerate(shuffled.tolist())
    }


# --------------------------------------------------------------------------- tiling
def pad_to_multiple(array: np.ndarray, size: int, fill: float) -> np.ndarray:
    """Pad the bottom/right of an (H, W, ...) array to a multiple of ``size``."""
    height, width = array.shape[:2]
    new_h = ((height + size - 1) // size) * size
    new_w = ((width + size - 1) // size) * size
    if (new_h, new_w) == (height, width):
        return array
    padded = np.full((new_h, new_w, *array.shape[2:]), fill, dtype=array.dtype)
    padded[:height, :width] = array
    return padded


def tile_origins(height: int, width: int, size: int, edge_tiles: str) -> list[tuple[int, int]]:
    """Top-left corners of the non-overlapping tiles of an (H, W) frame.

    ``edge_tiles="pad"`` expects a frame already padded to a multiple of
    ``size`` and keeps every tile; ``"drop"`` keeps only complete tiles.
    """
    if edge_tiles == "pad":
        if height % size or width % size:
            raise ValueError("padded frame must be a multiple of the patch size")
    elif edge_tiles != "drop":
        raise ValueError("tiling.edge_tiles must be 'pad' or 'drop'")
    rows, cols = height // size, width // size
    return [(r * size, c * size) for r in range(rows) for c in range(cols)]


# --------------------------------------------------------------------------- normalization
def stride_sample(array: np.ndarray, n_channels: int, samples: int) -> np.ndarray:
    """Deterministic per-image pixel sample: ``reshape(-1, C)[::max(1, n // samples)][:samples]``."""
    flat = np.asarray(array).reshape(-1, n_channels)
    if flat.shape[0] > samples:
        flat = flat[:: max(1, flat.shape[0] // samples)][:samples]
    return flat


def log_normalize(
    array: np.ndarray,
    quantiles: Sequence[float],
    *,
    divide_by_log2: bool = False,
    output_dtype: str = "preserve_input",
) -> np.ndarray:
    """``uint8(ln(1 + min(x, q) / q) * 255)`` per channel.

    The ``uint8`` values are written into an array of the input dtype when
    ``output_dtype="preserve_input"``, so the stored range is 0 to
    ``floor(255 * ln 2) = 176``. ``divide_by_log2=True`` maps ``q`` to 255.
    A channel with ``q <= 0`` (or a non-finite ``q``) is written as zeros.
    """
    values = np.asarray(array)
    q_values = [float(value) for value in quantiles]
    if values.shape[-1] != len(q_values):
        raise ValueError("Target channel count does not match quantile count")
    dtype = values.dtype if output_dtype == "preserve_input" else np.dtype(output_dtype)
    out = np.zeros(values.shape, dtype=dtype)
    for index, q in enumerate(q_values):
        if not np.isfinite(q) or q <= 0:
            continue
        transformed = np.log1p(np.clip(values[..., index], 0, q) / q)
        if divide_by_log2:
            transformed = transformed / np.log(2.0)
        out[..., index] = np.clip(transformed * 255, 0, 255).astype(np.uint8)
    return out


# --------------------------------------------------------------------------- patch QC
def plain_nmi(x: np.ndarray, y: np.ndarray, bins: int = 64) -> float:
    """Whole-tile histogram NMI ``2 MI / (H(X) + H(Y))`` (diagnostic only)."""
    histogram, _, _ = np.histogram2d(
        np.asarray(x).reshape(-1), np.asarray(y).reshape(-1), bins=bins, range=[[0, 255], [0, 255]]
    )
    total = float(histogram.sum())
    if total <= 0:
        return 0.0
    joint = histogram / total
    px, py = joint.sum(axis=1), joint.sum(axis=0)
    hx = -float(np.sum(px[px > 0] * np.log(px[px > 0])))
    hy = -float(np.sum(py[py > 0] * np.log(py[py > 0])))
    hxy = -float(np.sum(joint[joint > 0] * np.log(joint[joint > 0])))
    return float(2 * (hx + hy - hxy) / (hx + hy)) if hx + hy > 0 else 0.0


def robust_nmi(
    he_reference: np.ndarray,
    nuclear: np.ndarray,
    *,
    sigma: float = 1.5,
    bins: int = 16,
    min_foreground: int = 100,
) -> float:
    """Robust NMI of the patch filter.

    Both images are blurred with ``cv2.GaussianBlur`` (kernel from ``sigma``)
    in their own dtype, quantized with ``// (256 // bins)``, restricted to
    pixels that are nonzero in either image (``min_foreground`` pixels or more,
    otherwise 0) and scored with ``sklearn.metrics.normalized_mutual_info_score``.
    """
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Patch QC requires opencv-python-headless; install requirements-preprocessing.txt") from exc
    from sklearn.metrics import normalized_mutual_info_score

    def _blur(image: np.ndarray) -> np.ndarray:
        data = np.asarray(image)
        if data.dtype not in (np.uint8, np.uint16, np.int16, np.float32, np.float64):
            data = data.astype(np.float64)
        return cv2.GaussianBlur(np.ascontiguousarray(data), (0, 0), sigmaX=sigma)

    step = 256 // bins
    h_quant = (_blur(he_reference) // step).astype(np.uint8)
    n_quant = (_blur(nuclear) // step).astype(np.uint8)
    foreground = (h_quant > 0) | (n_quant > 0)
    if int(np.sum(foreground)) < min_foreground:
        return 0.0
    return float(normalized_mutual_info_score(h_quant[foreground].flatten(), n_quant[foreground].flatten()))


# --------------------------------------------------------------------------- segmentation
def minmax(array: np.ndarray) -> np.ndarray:
    """``(x - min) / (max - min + 1e-6)`` over the whole array."""
    values = np.asarray(array, dtype=np.float64)
    return (values - values.min()) / (values.max() - values.min() + 1e-6)


def mesmer_input(nuclear: np.ndarray, boundary: np.ndarray) -> np.ndarray:
    """Two-channel Mesmer input of one FOV: min-max nuclear image and the
    maximum of the independently min-max scaled boundary channels."""
    boundary = np.asarray(boundary)
    if boundary.ndim == 2:
        boundary = boundary[..., None]
    reduced = np.max(np.stack([minmax(boundary[..., k]) for k in range(boundary.shape[-1])], axis=-1), axis=-1)
    return np.stack([minmax(nuclear), reduced], axis=-1)[None]


# --------------------------------------------------------------------------- cell table
class CellAccumulator:
    """Per-FOV accumulation of cell area, centroid and intensity sums over tiles."""

    def __init__(self, cell_ids: np.ndarray, n_channels: int):
        self.ids = np.asarray(cell_ids, dtype=np.int64)
        n = self.ids.size
        self.area = np.zeros(n, dtype=np.float64)
        self.sum_y = np.zeros(n, dtype=np.float64)
        self.sum_x = np.zeros(n, dtype=np.float64)
        self.sum_norm = np.zeros((n, n_channels), dtype=np.float64)
        self.sum_raw = np.zeros((n, n_channels), dtype=np.float64)

    def add(self, mask: np.ndarray, norm: np.ndarray, raw: np.ndarray, y_offset: int, x_offset: int) -> None:
        labels = np.asarray(mask).astype(np.int64)
        foreground = labels > 0
        if not np.any(foreground):
            return
        rows = np.searchsorted(self.ids, labels[foreground])
        n = self.ids.size
        yy, xx = np.nonzero(foreground)
        self.area += np.bincount(rows, minlength=n)
        self.sum_y += np.bincount(rows, weights=yy.astype(np.float64) + y_offset, minlength=n)
        self.sum_x += np.bincount(rows, weights=xx.astype(np.float64) + x_offset, minlength=n)
        for channel in range(self.sum_norm.shape[1]):
            self.sum_norm[:, channel] += np.bincount(
                rows, weights=np.asarray(norm[..., channel], dtype=np.float64)[foreground], minlength=n
            )
            self.sum_raw[:, channel] += np.bincount(
                rows, weights=np.asarray(raw[..., channel], dtype=np.float64)[foreground], minlength=n
            )

    def finalize(self, patch_size: int) -> dict[str, np.ndarray]:
        area = self.area.copy()
        area[area == 0] = np.nan
        centroid_y = (self.sum_y / self.area).astype(np.float32)
        centroid_x = (self.sum_x / self.area).astype(np.float32)
        return {
            "cell_id": self.ids,
            "area": self.area.astype(np.int64),
            "centroid_y": centroid_y,
            "centroid_x": centroid_x,
            "patch_row": (centroid_y // patch_size).astype(np.int32),
            "patch_col": (centroid_x // patch_size).astype(np.int32),
            "mean_norm": (self.sum_norm / area[:, None]).astype(np.float32),
            "mean_raw": (self.sum_raw / area[:, None]).astype(np.float32),
        }


# --------------------------------------------------------------------------- GMM labels
def collect_gmm_samples(
    fov_names: Sequence[str],
    fov_values: dict[str, np.ndarray],
    *,
    positive_only: bool = True,
    max_cells_per_marker: int = 500_000,
    per_fov_cap: int = 20_000,
    min_cells_to_fit: int = 2000,
    seed: int = 42,
) -> tuple[list[list[np.ndarray]], np.ndarray]:
    """Per-marker fit samples, balanced across FOVs.

    ``fov_names`` are visited in an order shuffled by ``default_rng(seed)``.
    From each FOV ``min(ceil(cap / S), per_fov_cap)`` random cells with finite
    values in every marker are drawn (``S`` = number of FOVs) and, per marker,
    the positive values are kept. Markers that still have fewer than
    ``min_cells_to_fit`` values are topped up in a second pass.
    """
    rng = np.random.default_rng(seed)
    names = list(fov_names)
    n_channels = next(iter(fov_values.values())).shape[1] if fov_values else 0
    quota = min(int(np.ceil(max_cells_per_marker / max(len(names), 1))), per_fov_cap)
    samples: list[list[np.ndarray]] = [[] for _ in range(n_channels)]
    totals = np.zeros(n_channels, dtype=np.int64)
    paths = names.copy()
    rng.shuffle(paths)

    def _take(matrix: np.ndarray, n_rows: int, only: np.ndarray | None) -> None:
        values = np.asarray(matrix, dtype=np.float32)
        valid_rows = np.where(np.isfinite(values).all(axis=1))[0]
        if valid_rows.size == 0:
            return
        take = rng.choice(valid_rows, size=min(n_rows, valid_rows.size), replace=False)
        chunk = values[take, :]
        for channel in range(n_channels):
            if only is not None and not only[channel]:
                continue
            x = chunk[:, channel]
            if positive_only:
                x = x[x > 0]
            if x.size == 0:
                continue
            samples[channel].append(x.astype(np.float64))
            totals[channel] += x.size

    for name in paths:
        _take(fov_values[name], quota, None)
    if np.any(totals < min_cells_to_fit):
        rng.shuffle(paths)
        extra = min(per_fov_cap, max(1024, quota * 2))
        for name in paths:
            if not np.any(totals < min_cells_to_fit):
                break
            _take(fov_values[name], extra, totals < min_cells_to_fit)
    return samples, totals


def cap_samples(parts: list[np.ndarray], cap: int, rng: np.random.Generator) -> np.ndarray:
    if not parts:
        return np.empty((0,), dtype=np.float64)
    values = np.concatenate(parts, axis=0)
    if values.size <= cap:
        return values
    return values[rng.choice(values.size, size=cap, replace=False)]


def separation(means: Iterable[float], stds: Iterable[float]) -> float:
    """``|mu_hi - mu_lo| / sqrt(0.5 * (s_lo^2 + s_hi^2))``."""
    m = np.asarray(list(means), dtype=float)
    v = np.asarray(list(stds), dtype=float) ** 2
    denom = math.sqrt(0.5 * float(v.sum()))
    return float(abs(m.max() - m.min()) / denom) if denom > 0 else float("nan")


def fit_marker_gmm(values: np.ndarray, seed: int = 42) -> tuple[Any, dict[str, Any]]:
    from sklearn.mixture import GaussianMixture

    model = GaussianMixture(n_components=2, random_state=seed).fit(np.asarray(values).reshape(-1, 1))
    means = model.means_.reshape(-1)
    stds = np.sqrt(model.covariances_.reshape(-1))
    high = int(np.argmax(means))
    return model, {
        "status": "ok",
        "means": means.tolist(),
        "stds": stds.tolist(),
        "weights": model.weights_.reshape(-1).tolist(),
        "high_component": high,
        "n_samples_fit": int(np.asarray(values).size),
    }


def posterior_high(model: Any, values: np.ndarray, high: int) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    probs = np.full(x.shape, np.nan, dtype=np.float32)
    finite = np.isfinite(x)
    if np.any(finite):
        probs[finite] = model.predict_proba(x[finite].reshape(-1, 1))[:, high].astype(np.float32)
    return probs
