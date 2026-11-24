"""Marker-defined spatial statistics: cross-type L function and local niches.

Both functions take binary positivity labels (reference labels, or the labels a
method's readout assigns to predicted cells) and cell centroids in micrometers.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.spatial import cKDTree

NICHE_NAMES = ["other", "primary_rich", "immune_rich", "mixed"]


def cross_l_function(
    xy_um: np.ndarray,
    positive_a: np.ndarray,
    positive_b: np.ndarray,
    radii_um: Sequence[float] = tuple(range(5, 51, 5)),
) -> dict[str, np.ndarray]:
    """Cross-type Ripley K and L between cells positive for marker a and marker b.

    The observation window is the bounding rectangle of the centroids, with the
    rectangular translation edge correction ``|W|^2 / |W ∩ (W + h)|``. Pairs of
    distinct cells contribute in both orientations, and the denominator is the
    number of ordered pairs of distinct cells ``n_a * n_b - n_ab``.
    Returns K, L and ``H = L - r`` at each radius.
    """
    xy = np.asarray(xy_um, dtype=float)
    a = np.asarray(positive_a, dtype=bool)
    b = np.asarray(positive_b, dtype=bool)
    radii = np.asarray(radii_um, dtype=float)
    width, height = np.ptp(xy, axis=0)
    area = width * height
    if area <= 0:
        raise ValueError("Cell centroids must span a two-dimensional window")
    pairs = cKDTree(xy).query_pairs(float(radii.max()), output_type="ndarray")
    u, v = pairs.T if len(pairs) else (np.zeros(0, int), np.zeros(0, int))
    delta = np.abs(xy[u] - xy[v])
    dist = np.sqrt((delta**2).sum(1))
    order = np.argsort(dist)
    u, v, delta, dist = u[order], v[order], delta[order], dist[order]
    end = np.searchsorted(dist, radii, side="right")
    overlap = (width - delta[:, 0]) * (height - delta[:, 1])
    weight = area**2 / overlap
    n_a, n_b, n_ab = int(a.sum()), int(b.sum()), int((a & b).sum())
    denominator = n_a * n_b - n_ab
    signal = (a[u] & b[v]).astype(float) + (a[v] & b[u]).astype(float)
    cumulative = np.cumsum(weight * signal)
    counted = np.where(end > 0, cumulative[np.maximum(end - 1, 0)], 0.0)
    k_values = counted / denominator if denominator > 0 else np.full(len(radii), np.nan)
    l_values = np.sqrt(k_values / np.pi)
    return {"radius_um": radii, "K": k_values, "L": l_values, "H": l_values - radii, "n_a": n_a, "n_b": n_b, "n_ab": n_ab}


def cross_l_error(reference: dict, predicted: dict, min_cells: int = 10) -> float:
    """Mean absolute difference of ``L(r) - r`` over the radii; NaN without support."""
    if min(reference["n_a"], reference["n_b"], predicted["n_a"], predicted["n_b"]) < min_cells:
        return float("nan")
    return float(np.nanmean(np.abs(predicted["H"] - reference["H"])))


def knn_excluding_self(xy: np.ndarray, k: int = 8) -> np.ndarray:
    """Exact k nearest other cells; ties at the k-th distance resolved by row order."""
    xy = np.asarray(xy, dtype=float)
    n = len(xy)
    if n < 2:
        raise ValueError("At least two cells are required")
    k = min(k, n - 1)
    tree = cKDTree(xy)
    distances, candidates = tree.query(xy, k=min(k + 2, n))
    out = np.empty((n, k), dtype=np.int64)
    for i, (dist, idx) in enumerate(zip(distances, candidates)):
        keep = idx != i
        idx, dist = idx[keep], dist[keep]
        order = np.lexsort((idx, dist))
        idx, dist = idx[order], dist[order]
        if len(idx) > k and dist[k] == dist[k - 1]:
            idx = np.asarray(tree.query_ball_point(xy[i], np.nextafter(dist[k - 1], np.inf)), dtype=np.int64)
            idx = idx[idx != i]
            squared = ((xy[idx] - xy[i]) ** 2).sum(1)
            idx = idx[np.lexsort((idx, squared))]
        out[i] = idx[:k]
    return out


def label_niches(fractions: np.ndarray, primary_high: float = 0.5, low: float = 0.25) -> np.ndarray:
    """Niche of each cell from the local positive fractions.

    Column 0 is the primary marker (for example Pan-CK), the other columns are
    immune markers. Primary-rich: primary >= 0.5 and largest immune fraction
    < 0.25; immune-rich: primary < 0.25 and largest immune fraction >= 0.5;
    mixed: both >= 0.25; other otherwise.
    """
    fractions = np.asarray(fractions, dtype=float)
    primary = fractions[:, 0]
    immune = fractions[:, 1:].max(axis=1)
    out = np.zeros(len(fractions), dtype=np.int8)
    out[(primary >= primary_high) & (immune < low)] = 1
    out[(primary < low) & (immune >= primary_high)] = 2
    out[(primary >= low) & (immune >= low)] = 3
    return out


def marker_niches(xy: np.ndarray, positives: np.ndarray, k: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Niche labels and local fractions among the k nearest neighbors of every cell.

    ``positives`` is an (n_cells, n_markers) boolean array with the primary marker first.
    """
    neighbors = knn_excluding_self(xy, k)
    fractions = np.asarray(positives, dtype=float)[neighbors].mean(axis=1)
    return label_niches(fractions), fractions
