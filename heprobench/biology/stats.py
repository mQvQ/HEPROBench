"""Agreement statistics shared by the biological evaluation modules."""
from __future__ import annotations

from typing import Callable, Mapping, Sequence

import numpy as np


def confusion(truth: np.ndarray, pred: np.ndarray, n_classes: int) -> np.ndarray:
    """Confusion matrix over cells where both labels are valid (>= 0)."""
    truth = np.asarray(truth, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)
    ok = (truth >= 0) & (pred >= 0)
    flat = truth[ok] * n_classes + pred[ok]
    return np.bincount(flat, minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def kappa_from_confusion(cm: np.ndarray) -> float:
    cm = np.asarray(cm, dtype=float)
    n = cm.sum()
    if n == 0:
        return float("nan")
    po = np.trace(cm) / n
    pe = float((cm.sum(0) * cm.sum(1)).sum()) / n**2
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def confusion_metrics(cm: np.ndarray, names: Sequence[str], min_true: int = 20) -> dict:
    """Cohen's kappa, accuracy, macro-F1 and per-class F1 from a confusion matrix.

    Macro-F1 averages the F1 of classes with at least ``min_true`` reference cells;
    per-class F1 is reported as NaN for the other classes.
    """
    cm = np.asarray(cm, dtype=float)
    n = cm.sum()
    tp = np.diag(cm)
    n_true = cm.sum(1)
    n_pred = cm.sum(0)
    f1 = np.divide(2 * tp, n_true + n_pred, out=np.full(len(tp), np.nan), where=(n_true + n_pred) > 0)
    eligible = n_true >= min_true
    accuracy = tp.sum() / n if n else float("nan")
    return {
        "n": int(n),
        "accuracy": float(accuracy),
        "kappa": kappa_from_confusion(cm),
        "macro_f1": float(np.nanmean(f1[eligible])) if eligible.any() else float("nan"),
        "f1": {name: (float(f1[i]) if n_true[i] >= min_true else float("nan")) for i, name in enumerate(names)},
    }


def merge_confusion(cm: np.ndarray, class_names: Sequence[str], merge_map: Mapping[str, Sequence[str]]) -> tuple[np.ndarray, list[str]]:
    """Collapse a confusion matrix to coarser groups (e.g. tumor / immune / stromal)."""
    groups = list(merge_map)
    index = []
    for name in class_names:
        hits = [g for g, members in merge_map.items() if name in members]
        if len(hits) != 1:
            raise ValueError(f"Class {name!r} must belong to exactly one group, found {hits}")
        index.append(groups.index(hits[0]))
    index = np.asarray(index)
    out = np.zeros((len(groups), len(groups)))
    np.add.at(out, (index[:, None].repeat(len(class_names), 1), index[None, :].repeat(len(class_names), 0)), np.asarray(cm, float))
    return out, groups


def submatrix(cm: np.ndarray, class_names: Sequence[str], keep: Sequence[str]) -> np.ndarray:
    """Rows and columns of ``keep``: cells annotated and predicted within these classes."""
    mask = np.isin(np.asarray(class_names), list(keep))
    return np.asarray(cm)[np.ix_(mask, mask)]


def region_bootstrap(
    per_region_cm: Mapping[str, np.ndarray],
    per_region_values: Mapping[str, Sequence[float]],
    names: Sequence[str],
    *,
    n_boot: int = 1000,
    rng: np.random.Generator,
    min_true: int = 20,
) -> tuple[list[dict], np.ndarray]:
    """Resample regions with replacement.

    Returns the pooled confusion metrics of every resample and the region means of
    ``per_region_values`` (one row per resample).
    """
    regions = list(per_region_cm)
    pooled, means = [], []
    for _ in range(n_boot):
        pick = rng.choice(len(regions), len(regions))
        cm = sum(per_region_cm[regions[i]] for i in pick)
        pooled.append(confusion_metrics(cm, names, min_true))
        means.append(np.nanmean([per_region_values[regions[i]] for i in pick], 0))
    return pooled, np.asarray(means)


def percentile_interval(values: Sequence[float]) -> list[float]:
    arr = np.asarray(values, dtype=float)
    return [float(np.nanpercentile(arr, 2.5)), float(np.nanpercentile(arr, 97.5))]


def bootstrap_statistic(values: Sequence[float], rng: np.random.Generator, stat: Callable = np.mean, n_boot: int = 1000) -> list[float]:
    """Point estimate, 95% percentile interval and count of finite values."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return [float("nan"), float("nan"), float("nan"), 0]
    draws = [stat(rng.choice(x, len(x))) for _ in range(n_boot)]
    return [float(stat(x)), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5)), int(len(x))]
