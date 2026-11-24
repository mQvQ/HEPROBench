"""Transfer of published cell annotations to benchmark cells.

Published cells are matched to the cells of the benchmark within each region as
mutual nearest neighbors within a radius (about 4 µm). Before matching, a
per-region translation is refined from the median displacement of published
cells to their nearest benchmark cell; both coordinate sets must be in the same
image frame and pixel size.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def refine_translation(ours: np.ndarray, published: np.ndarray, *, search_px: float = 15.0, iterations: int = 3, max_shift_px: float = 30.0) -> tuple[np.ndarray, bool]:
    """Median displacement from published cells to their nearest benchmark cell.

    Returns the translation to add to ``ours`` and whether it was accepted
    (translations larger than ``max_shift_px`` are reset to zero).
    """
    t = np.zeros(2)
    tree = cKDTree(ours)
    for _ in range(iterations):
        d, j = tree.query(published - t, distance_upper_bound=search_px)
        ok = np.isfinite(d)
        if ok.sum() < 10:
            break
        t = t + np.median((published - t)[ok] - ours[j[ok]], axis=0)
    if np.abs(t).max() > max_shift_px:
        return np.zeros(2), False
    return t, True


def mutual_nearest(ours: np.ndarray, published: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One-to-one mutual nearest neighbors within ``radius``.

    Returns indices into ``ours`` and ``published`` and the distances.
    """
    tree_pub, tree_ours = cKDTree(published), cKDTree(ours)
    d_ours, j_ours = tree_pub.query(ours)
    _, j_pub = tree_ours.query(published)
    idx = np.arange(len(ours))
    mutual = j_pub[j_ours] == idx
    keep = mutual & (d_ours <= radius)
    return idx[keep], j_ours[keep], d_ours[keep]


def match_region(
    ours: pd.DataFrame,
    published: pd.DataFrame,
    *,
    radius_um: float,
    pixel_size_um: float,
    label_columns: list[str],
    our_xy: tuple[str, str] = ("x", "y"),
    published_xy: tuple[str, str] = ("x", "y"),
    refine: bool = True,
) -> pd.DataFrame:
    """Annotate the cells of one region with the labels of their matched published cell."""
    q = ours[list(our_xy)].to_numpy(float)
    p = published[list(published_xy)].to_numpy(float)
    shift, accepted = refine_translation(q, p) if refine else (np.zeros(2), True)
    a, b, d = mutual_nearest(q + shift, p, radius_um / pixel_size_um)
    out = ours.iloc[a][["cell_id"]].reset_index(drop=True)
    out["match_distance_um"] = d * pixel_size_um
    for column in label_columns:
        out[column] = published[column].to_numpy()[b]
    out.attrs.update(shift_px=shift.tolist(), shift_accepted=accepted)
    return out
