"""Cellular neighborhoods and neighborhood enrichment from cell-type labels.

Cellular neighborhoods: for each cell, the fractions of the classes among the
cell and its nearest neighbors (10 cells including the index cell by default)
are computed. Centroids of these compositions are computed for each annotated
neighborhood from the annotated cell types of training cells; test cells are
assigned to the nearest centroid using annotated, upper-bound or predicted cell
types, and compared with the annotated neighborhood.

Neighborhood enrichment: on a directed nearest-neighbor graph (10 neighbors,
index cell excluded), the enrichment of class ``b`` around class ``a`` is
``log2((O_ab + 0.5) / (E_ab + 0.5))`` with ``E_ab`` the mean over label
permutations within the region. Edge counts are symmetrized.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr


def knn_including_self(xy: np.ndarray, k: int = 10) -> np.ndarray:
    """Indices of the ``k`` nearest cells, the cell itself included (first column)."""
    xy = np.asarray(xy, dtype=float)
    nn = cKDTree(xy).query(xy, k=min(k, len(xy)))[1]
    return nn[:, None] if nn.ndim == 1 else nn


def window_composition(labels: np.ndarray, neighbors: np.ndarray, n_classes: int) -> np.ndarray:
    """Class fractions among each cell's neighbors; cells with label < 0 are not counted."""
    labels = np.asarray(labels)
    onehot = np.zeros((len(labels), n_classes))
    valid = labels >= 0
    onehot[np.flatnonzero(valid), labels[valid]] = 1
    counts = onehot[neighbors].sum(1)
    total = counts.sum(1, keepdims=True)
    return np.divide(counts, total, out=np.zeros_like(counts), where=total > 0)


def neighborhood_centroids(windows: np.ndarray, neighborhood: np.ndarray, n_neighborhoods: int) -> np.ndarray:
    """Mean window composition of each annotated neighborhood."""
    return np.vstack([windows[neighborhood == j].mean(0) for j in range(n_neighborhoods)])


def assign_neighborhood(windows: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Nearest centroid (Euclidean)."""
    return np.argmin(((windows[:, None, :] - centroids[None]) ** 2).sum(2), 1)


def knn_edges(xy: np.ndarray, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Directed edges from every cell to its ``k`` nearest other cells."""
    nn = cKDTree(np.asarray(xy, float)).query(xy, k=min(k + 1, len(xy)))[1]
    src = np.repeat(np.arange(len(xy)), nn.shape[1] - 1)
    dst = nn[:, 1:].ravel()
    return src, dst


def edge_counts(labels: np.ndarray, src: np.ndarray, dst: np.ndarray, n_labels: int) -> np.ndarray:
    c = np.bincount(labels[src].astype(np.int64) * n_labels + labels[dst], minlength=n_labels * n_labels).reshape(n_labels, n_labels)
    return c + c.T


def enrichment(labels: np.ndarray, src: np.ndarray, dst: np.ndarray, n_labels: int, n_perm: int, rng: np.random.Generator):
    """Observed edge counts and the mean and SD of the counts under label permutation."""
    observed = edge_counts(labels, src, dst, n_labels)
    perms = np.stack([edge_counts(labels[rng.permutation(len(labels))], src, dst, n_labels) for _ in range(n_perm)])
    return observed, perms.mean(0), perms.std(0)


def region_enrichment(
    reference_labels: np.ndarray,
    variant_labels: dict[str, np.ndarray],
    xy: np.ndarray,
    class_names: Sequence[str],
    *,
    k: int = 10,
    n_perm: int = 1000,
    rng: np.random.Generator,
    min_cells: int = 10,
    min_expected: float = 5.0,
) -> pd.DataFrame:
    """Reference and predicted log2 enrichment and z-scores per class pair of one region.

    Labels are class indices ``0..K-1``; cells of excluded annotated types carry
    the label ``K`` in every table and take part in the graph and permutations
    but are not scored. The reference is permuted first, then each variant in
    the order given. Pairs are kept when both classes have at least
    ``min_cells`` reference cells and the reference expectation is at least
    ``min_expected`` edges.
    """
    n_classes = len(class_names)
    n_labels = n_classes + 1
    src, dst = knn_edges(xy, k)
    ref = enrichment(reference_labels, src, dst, n_labels, n_perm, rng)
    counts = np.bincount(reference_labels, minlength=n_labels)
    rows = []
    for variant, labels in variant_labels.items():
        pred = enrichment(labels, src, dst, n_labels, n_perm, rng)
        for i in range(n_classes):
            for j in range(i, n_classes):
                if counts[i] < min_cells or counts[j] < min_cells or ref[1][i, j] < min_expected:
                    continue
                row = {"variant": variant, "pair": f"{class_names[i]}|{class_names[j]}"}
                for tag, (obs, exp, sd) in (("gt", ref), ("pr", pred)):
                    o, e, sdv = obs[i, j], exp[i, j], sd[i, j]
                    row[f"{tag}_log2"] = float(np.log2((o + 0.5) / (e + 0.5)))
                    row[f"{tag}_z"] = float((o - e) / sdv) if sdv > 0 else 0.0
                rows.append(row)
    return pd.DataFrame(rows, columns=["variant", "pair", "gt_log2", "gt_z", "pr_log2", "pr_z"])


def enrichment_pairs(reference_labels, predicted_labels, xy, class_names, **kwargs) -> pd.DataFrame:
    """Single-variant form of :func:`region_enrichment`."""
    return region_enrichment(reference_labels, {"prediction": predicted_labels}, xy, class_names, **kwargs).drop(columns="variant")


def enrichment_region_summary(pairs: pd.DataFrame) -> dict[str, float]:
    """Agreement of predicted with reference enrichment within one region."""
    q = pairs
    significant = q[np.abs(q.gt_z) > 1.96]
    spearman = (
        float(spearmanr(q.gt_log2, q.pr_log2).statistic)
        if len(q) >= 3 and q.gt_log2.std() > 0 and q.pr_log2.std() > 0
        else float("nan")
    )
    mean_abs_gt = float(np.abs(q.gt_log2).mean()) if len(q) else float("nan")
    return {
        "n_pairs": int(len(q)),
        "spearman": spearman,
        "sign_agree": float((np.sign(significant.gt_z) == np.sign(significant.pr_z)).mean()) if len(significant) else float("nan"),
        "ratio": float(np.abs(q.pr_log2).mean() / mean_abs_gt) if mean_abs_gt and mean_abs_gt > 0 else float("nan"),
        "mae": float(np.abs(q.gt_log2 - q.pr_log2).mean()) if len(q) else float("nan"),
        "null_mae": mean_abs_gt,
    }


def pooled_strength_ratio(pairs_all_regions: pd.DataFrame) -> float:
    """Ratio of mean absolute predicted to reference enrichment after averaging each pair over regions."""
    per_pair = pairs_all_regions.groupby("pair")[["gt_log2", "pr_log2"]].mean()
    return float(np.abs(per_pair.pr_log2).mean() / np.abs(per_pair.gt_log2).mean())
