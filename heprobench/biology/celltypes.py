"""Cell-type evaluation against reference annotations.

A gradient-boosted classifier is trained on the measured intensities of lineage
markers of training cells, expressed as percentile ranks within a configurable
group of cells (for example a TMA or a slide, within a split). The frozen
classifier is applied to the measured intensities of the test cells (upper
bound) and to the intensities predicted by each method, each ranked within the
same groups. Agreement with the annotation is measured by Cohen's kappa per
region, pooled kappa and macro-F1, with region-bootstrap confidence intervals;
composition agreement is the Spearman correlation of per-region class
proportions, averaged over classes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from .stats import (
    confusion,
    confusion_metrics,
    kappa_from_confusion,
    merge_confusion,
    percentile_interval,
    region_bootstrap,
    submatrix,
)

DEFAULT_CLASSIFIER = {
    "objective": "multi:softprob",
    "n_estimators": 2000,
    "learning_rate": 0.05,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "reg_lambda": 1.0,
    "tree_method": "hist",
    "random_state": 0,
    "n_jobs": 8,
    "early_stopping_rounds": 30,
    "eval_metric": "mlogloss",
}


@dataclass
class ClassSet:
    """Mapping from annotated labels to evaluation classes."""

    merge_map: dict[str, list[str]]
    excluded: list[str] = field(default_factory=list)

    @property
    def names(self) -> list[str]:
        return list(self.merge_map)

    def encode(self, labels: pd.Series) -> np.ndarray:
        """Class index per cell; -1 for excluded or unknown labels."""
        lookup = {member: i for i, name in enumerate(self.merge_map) for member in self.merge_map[name]}
        return labels.map(lookup).fillna(-1).astype(int).to_numpy()


def percentile_ranks(values: np.ndarray) -> np.ndarray:
    """Per-column percentile rank (average ties) divided by the number of rows."""
    values = np.asarray(values, dtype=float)
    return rankdata(values, axis=0) / len(values)


def grouped_percentile_ranks(frame: pd.DataFrame, markers: Sequence[str], group_columns: Sequence[str]) -> np.ndarray:
    """Percentile ranks of ``markers`` computed separately within each group of rows."""
    out = np.empty((len(frame), len(markers)), dtype=float)
    values = frame[list(markers)].to_numpy(dtype=float)
    keys = frame[list(group_columns)].astype(str).agg("\x1f".join, axis=1) if group_columns else pd.Series("", index=frame.index)
    for _, positions in pd.Series(np.arange(len(frame)), index=frame.index).groupby(keys.to_numpy()):
        idx = positions.to_numpy()
        out[idx] = percentile_ranks(values[idx])
    return out


def train_classifier(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_valid: np.ndarray,
    y_valid: np.ndarray,
    params: Mapping[str, Any] | None = None,
):
    """XGBoost multi-class classifier with early stopping on the validation cells."""
    import xgboost as xgb

    settings = {**DEFAULT_CLASSIFIER, **(params or {})}
    model = xgb.XGBClassifier(**settings)
    model.fit(x_train, y_train, eval_set=[(x_valid, y_valid)], verbose=False)
    return model


def composition_spearman(truth_by_region: Mapping[str, np.ndarray], pred_by_region: Mapping[str, np.ndarray], names: Sequence[str]) -> tuple[dict[str, float], float]:
    """Spearman correlation across regions of the per-region class proportions."""
    k = len(names)
    rows = []
    for region, truth in truth_by_region.items():
        pred = pred_by_region[region]
        ok = (truth >= 0) & (pred >= 0)
        rows.append([np.mean(truth[ok] == j) for j in range(k)] + [np.mean(pred[ok] == j) for j in range(k)])
    table = np.asarray(rows)
    rho = {}
    for j, name in enumerate(names):
        a, b = table[:, j], table[:, k + j]
        rho[name] = float(spearmanr(a, b).statistic) if a.std() > 0 and b.std() > 0 else float("nan")
    return rho, float(np.nanmean(list(rho.values())))


def summarize_labels(
    truth_by_region: Mapping[str, np.ndarray],
    pred_by_region: Mapping[str, np.ndarray],
    names: Sequence[str],
    *,
    rng: np.random.Generator,
    n_boot: int = 1000,
    min_true: int = 20,
) -> tuple[dict, dict, dict]:
    """Region-mean and pooled kappa / macro-F1 with region-bootstrap intervals."""
    k = len(names)
    cms, values = {}, {}
    for region, truth in truth_by_region.items():
        cm = confusion(truth, pred_by_region[region], k)
        cms[region] = cm
        m = confusion_metrics(cm, names, min_true)
        values[region] = [m["kappa"], m["macro_f1"]]
    pooled = confusion_metrics(sum(cms.values()), names, min_true)
    region_values = np.asarray(list(values.values()), dtype=float)
    if n_boot:
        boot, boot_means = region_bootstrap(cms, values, names, n_boot=n_boot, rng=rng, min_true=min_true)
    else:
        boot, boot_means = [{"kappa": np.nan, "macro_f1": np.nan, "f1": {n: np.nan for n in names}}], np.full((1, 2), np.nan)
    summary = {
        "region_kappa": float(np.nanmean(region_values[:, 0])),
        "region_kappa_ci": percentile_interval(boot_means[:, 0]),
        "region_macro_f1": float(np.nanmean(region_values[:, 1])),
        "region_macro_f1_ci": percentile_interval(boot_means[:, 1]),
        "pooled_kappa": pooled["kappa"],
        "pooled_kappa_ci": percentile_interval([b["kappa"] for b in boot]),
        "pooled_macro_f1": pooled["macro_f1"],
        "pooled_macro_f1_ci": percentile_interval([b["macro_f1"] for b in boot]),
        "accuracy": pooled["accuracy"],
        "n_cells": pooled["n"],
        "n_regions": len(cms),
    }
    per_class = {name: {"f1": pooled["f1"][name], "ci": percentile_interval([b["f1"][name] for b in boot])} for name in names}
    return summary, per_class, cms


def permute_within_regions(
    truth_by_region: Mapping[str, np.ndarray], pred_by_region: Mapping[str, np.ndarray], rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """Permutation control: shuffle the predicted labels of scored cells within each region."""
    out = {}
    for region, truth in truth_by_region.items():
        pred = pred_by_region[region].copy()
        scored = (truth >= 0) & (pred >= 0)
        pred[scored] = pred[scored][rng.permutation(int(scored.sum()))]
        out[region] = pred
    return out


def level_kappas(
    pooled_cm: np.ndarray,
    names: Sequence[str],
    compartments: Mapping[str, Sequence[str]] | None = None,
    subtype_groups: Sequence[str] | None = None,
) -> dict[str, float]:
    """Kappa at the class level, after merging into compartments, and within a compartment.

    ``subtype_groups`` lists the compartments whose member classes are scored among
    themselves (for example the immune subtypes): only cells annotated and
    predicted within these classes contribute.
    """
    out = {"class_kappa": kappa_from_confusion(pooled_cm)}
    if compartments:
        merged, _ = merge_confusion(pooled_cm, names, compartments)
        out["compartment_kappa"] = kappa_from_confusion(merged)
        if subtype_groups:
            members = [c for g in subtype_groups for c in compartments[g]]
            sub = submatrix(pooled_cm, names, members)
            out["subtype_kappa"] = kappa_from_confusion(sub)
            out["subtype_cells"] = int(sub.sum())
    return out
