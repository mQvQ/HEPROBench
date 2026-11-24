"""Agreement of predicted and measured intensities against spatial scale.

The cells of each region are grouped into non-overlapping square tiles whose
side is chosen per region so that the median number of cells per occupied tile
is closest to ``k`` (log-scale bisection). Predicted and measured cell-mean
intensities are averaged per tile and correlated within the region (Pearson);
correlations are then averaged over regions. ``k = 1`` is the cell level.
Controls use the same tiles: the number of cells per tile as the predictor, and
predicted cells permuted within the region before tiling.
"""
from __future__ import annotations

import hashlib
import math
from typing import Mapping, Sequence

import numpy as np

DEFAULT_LEVELS = (1, 4, 16, 64)


def tile_labels(xy: np.ndarray, side: float, x0: float, y0: float) -> tuple[np.ndarray, np.ndarray]:
    ix = np.floor((xy[:, 0] - x0) / side).astype(np.int64)
    iy = np.floor((xy[:, 1] - y0) / side).astype(np.int64)
    _, inverse, counts = np.unique(ix * (iy.max() + 1) + iy, return_inverse=True, return_counts=True)
    return inverse, counts


def choose_side(xy: np.ndarray, k: float, steps: int = 60) -> tuple[float, float, float, float]:
    """Tile side whose median occupied-tile count is closest to ``k`` on a log scale."""
    x0, y0 = xy.min(0)
    extent = max(np.ptp(xy[:, 0]), np.ptp(xy[:, 1]), 1e-6)
    lo, hi = math.log(extent / math.sqrt(len(xy)) / 100), math.log(extent * 1.01)
    best = None
    for _ in range(steps):
        mid = (lo + hi) / 2
        side = math.exp(mid)
        _, counts = tile_labels(xy, side, x0, y0)
        median = float(np.median(counts))
        error = abs(math.log(median / k))
        if best is None or error < best[0] - 1e-12 or (abs(error - best[0]) <= 1e-12 and side < best[1]):
            best = (error, side, median)
        if median >= k:
            hi = mid
        else:
            lo = mid
    return best[1], best[2], float(x0), float(y0)


def column_pearson(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a - a.mean(0)
    b = b - b.mean(0)
    den = np.sqrt((a * a).sum(0) * (b * b).sum(0))
    return np.divide((a * b).sum(0), den, out=np.full(a.shape[1], np.nan), where=den > 1e-300)


def region_scale_agreement(
    xy: np.ndarray,
    reference: np.ndarray,
    predictions: Mapping[str, np.ndarray],
    *,
    levels: Sequence[int] = DEFAULT_LEVELS,
    region_key: str = "",
    n_perm: int = 3,
    seed: int = 20261121,
    min_tiles: int = 10,
) -> dict[int, dict[str, np.ndarray]]:
    """Within-region Pearson r per marker at each tile level.

    ``reference`` and every prediction are (n_cells, n_markers) arrays over the
    same cells. Returns, per level, a mapping from variant name (each method,
    ``perm:<method>``, ``cells_per_tile``) to the per-marker correlation; tiles
    with fewer than ``ceil(k/4)`` cells are dropped, and a level needs at least
    ``min_tiles`` kept tiles.
    """
    xy = np.asarray(xy, dtype=float)
    reference = np.asarray(reference, dtype=float)
    n, n_markers = reference.shape
    digest = int(hashlib.sha256(region_key.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng([seed, digest])
    perms = [rng.permutation(n) for _ in range(n_perm)]
    out: dict[int, dict[str, np.ndarray]] = {}
    for k in levels:
        if k == 1:
            def aggregate(values):
                return values
            counts = np.ones(n)
        else:
            side, _, x0, y0 = choose_side(xy, k)
            inverse, counts_all = tile_labels(xy, side, x0, y0)
            order = np.argsort(inverse, kind="stable")
            starts = np.r_[0, np.cumsum(counts_all)[:-1]]
            keep = counts_all >= math.ceil(k / 4)

            def aggregate(values, order=order, starts=starts, counts_all=counts_all, keep=keep):
                return (np.add.reduceat(values[order], starts, axis=0) / counts_all[:, None])[keep]

            counts = counts_all[keep].astype(float)
        ref_tiles = aggregate(reference)
        if len(ref_tiles) < min_tiles:
            continue
        level = {}
        for name, pred in predictions.items():
            pred = np.asarray(pred, dtype=float)
            level[name] = column_pearson(aggregate(pred), ref_tiles)
            level[f"perm:{name}"] = np.nanmean([column_pearson(aggregate(pred[p]), ref_tiles) for p in perms], 0)
        level["cells_per_tile"] = column_pearson(np.repeat(counts[:, None], n_markers, 1), ref_tiles)
        out[k] = level
    return out
