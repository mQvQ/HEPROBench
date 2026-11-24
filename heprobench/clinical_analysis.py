"""Comparison, interpretable survival model and calibration (``python -m heprobench clinical-analysis``).

Stages
------
``compare``
    Paired patient bootstrap of the change in Harrell's C-index of each model
    against its H&E-only baseline, from the pooled out-of-fold risks of the deep
    models (``clinical_predictions.csv`` of ``heprobench clinical``). All models
    use the same bootstrap draws.
``cox``
    Interpretable L2-penalized Cox models on cell-level virtual features, on
    mean-pooled H&E patch features reduced to principal components within the
    training folds, and on both. The penalty is chosen by inner stratified
    cross-validation within the training patients. Out-of-fold risk scores are
    standardized within each fold and pooled to compute the C-index; contrasts
    use a within-fold paired patient bootstrap. Optionally, out-of-fold scores
    are tested in an unpenalized Cox model adjusted for clinical covariates and
    the H&E risk scores.
``calibration``
    Calibration slope (unpenalized Cox regression of the outcome on the pooled
    out-of-fold linear predictor) and integrated Brier score (inverse
    probability of censoring weighting; survival from each training fold's
    Breslow baseline hazard), with a paired patient bootstrap of the difference
    between a model and its baseline.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .experiment import load_experiment_config, parse_overrides, set_dotted

SCHEMA_VERSION = "heprobench_clinical_analysis_v1"
STAGES = ("compare", "cox", "calibration")


# ----------------------------------------------------------------------------- C-index


def c_index(time: np.ndarray, event: np.ndarray, risk: np.ndarray, *, tied_tol: float = 1e-8) -> float:
    """Harrell's C-index; higher risk means shorter survival."""
    from sksurv.metrics import concordance_index_censored

    return float(concordance_index_censored(np.asarray(event, bool), np.asarray(time, float), np.asarray(risk, float), tied_tol=tied_tol)[0])


def paired_bootstrap(
    time: np.ndarray,
    event: np.ndarray,
    risks: Mapping[str, np.ndarray],
    baselines: Mapping[str, str],
    *,
    folds: np.ndarray | None = None,
    n_boot: int = 10000,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pooled C-index with percentile CI per model and paired differences against baselines.

    Patients are resampled with replacement; the same draws are used for every
    model. Draws in which the C-index is undefined are redrawn.
    """
    names = sorted(risks)
    matrix = np.stack([np.asarray(risks[n], float) for n in names], axis=1)
    point = np.array([c_index(time, event, matrix[:, j]) for j in range(len(names))])
    rng = np.random.default_rng(seed)
    draws = []
    while len(draws) < n_boot:
        i = rng.integers(0, len(time), len(time))
        try:
            draws.append([c_index(time[i], event[i], matrix[i, j]) for j in range(len(names))])
        except ValueError:
            continue
    draws = np.asarray(draws)
    rows, deltas = [], []
    for k, name in enumerate(names):
        lo, hi = np.quantile(draws[:, k], [0.025, 0.975])
        row = {"model": name, "n": len(time), "events": int(np.sum(event)), "c_index": point[k], "ci_low": lo, "ci_high": hi}
        if folds is not None:
            row["fold_mean_c_index"] = float(np.mean([c_index(time[folds == f], event[folds == f], matrix[folds == f, k]) for f in np.unique(folds)]))
        rows.append(row)
        if name in baselines:
            b = names.index(baselines[name])
            diff = draws[:, k] - draws[:, b]
            dlo, dhi = np.quantile(diff, [0.025, 0.975])
            deltas.append({
                "model": name, "baseline": baselines[name], "delta_c_index": float(point[k] - point[b]),
                "ci_low": float(dlo), "ci_high": float(dhi),
                "p": float(min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean()))),
                "ci_excludes_zero": bool(dlo > 0 or dhi < 0),
            })
    return pd.DataFrame(rows), pd.DataFrame(deltas)


# ----------------------------------------------------------------------------- Cox models


def _fit_cox(frame: pd.DataFrame, columns: Sequence[str], penalty: float):
    from lifelines import CoxPHFitter

    median = frame[list(columns)].median()
    sd = frame[list(columns)].std()
    columns = [c for c in columns if np.isfinite(sd[c]) and sd[c] > 1e-10]
    median, sd = median[columns], sd[columns]
    z = (frame[columns].fillna(median) - median) / sd
    z["time"] = frame["time"].to_numpy()
    z["event"] = frame["event"].to_numpy()
    model = CoxPHFitter(penalizer=penalty).fit(z, "time", "event")
    return model, columns, median, sd


def _predict_cox(fitted, frame: pd.DataFrame) -> np.ndarray:
    model, columns, median, sd = fitted
    return np.asarray(model.predict_log_partial_hazard((frame[columns].fillna(median) - median) / sd))


def _pca_features(x: np.ndarray, train: np.ndarray, test: np.ndarray, n_components: int, seed: int):
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         PCA(n_components=n_components, svd_solver="randomized", random_state=seed), StandardScaler())
    return pipe.fit_transform(x[train]), pipe.transform(x[test])


def cross_validated_cox(
    frame: pd.DataFrame,
    columns: Sequence[str],
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    embedding: np.ndarray | None = None,
    penalties: Sequence[float] = (0.01, 0.1, 1.0, 10.0),
    inner_folds: int = 3,
    n_components: int = 32,
    seed: int = 20261020,
    keep_models: bool = False,
) -> tuple[pd.DataFrame, list]:
    """Out-of-fold risks of an L2-penalized Cox model.

    ``frame`` has columns ``patient``, ``time``, ``event`` and the feature
    columns; ``folds`` holds (train, test) row indices. ``embedding`` (patients
    x dimensions) is reduced to ``n_components`` principal components within
    each training set and appended to the features.
    """
    from lifelines.utils import concordance_index
    from sklearn.model_selection import StratifiedKFold

    columns = list(columns)
    pcs = [f"PC{j + 1}" for j in range(n_components)] if embedding is not None else []
    use = columns + pcs
    out, models = [], []

    def subset(index, z):
        d = frame.iloc[index][["patient", "time", "event"] + columns].reset_index(drop=True).copy()
        if z is not None:
            for j in range(n_components):
                d[f"PC{j + 1}"] = z[:, j]
        return d

    for k, (train, test) in enumerate(folds):
        inner = list(StratifiedKFold(inner_folds, shuffle=True, random_state=seed + k).split(train, frame.iloc[train].event))
        prepared = []
        for a, b in inner:
            za, zb = _pca_features(embedding, train[a], train[b], n_components, seed) if embedding is not None else (None, None)
            prepared.append((train[a], train[b], za, zb))
        scores = []
        for penalty in penalties:
            values = []
            for ti, vi, za, zb in prepared:
                try:
                    fitted = _fit_cox(subset(ti, za), use, penalty)
                    d = subset(vi, zb)
                    values.append(float(concordance_index(d.time, -_predict_cox(fitted, d), d.event)))
                except Exception:  # a failed inner fit disqualifies the penalty
                    pass
            scores.append(np.mean(values) if len(values) == inner_folds else -np.inf)
        penalty = list(penalties)[int(np.argmax(scores))]
        za, zb = _pca_features(embedding, train, test, n_components, seed) if embedding is not None else (None, None)
        fitted = _fit_cox(subset(train, za), use, penalty)
        d = subset(test, zb)
        d["risk"] = _predict_cox(fitted, d)
        d["fold"] = k
        d["penalty"] = penalty
        out.append(d[["patient", "time", "event", "risk", "fold", "penalty"]])
        if keep_models:
            models.append(fitted)
    oof = pd.concat(out).sort_values("patient").reset_index(drop=True)
    oof["risk_z"] = oof.groupby("fold").risk.transform(lambda r: (r - r.mean()) / r.std())
    return oof, models


def foldz_c_index(oof: pd.DataFrame) -> tuple[float, float]:
    """C-index of the pooled fold-standardized risks, and the mean C-index over folds."""
    from lifelines.utils import concordance_index

    pooled = float(concordance_index(oof.time, -oof.risk_z, oof.event))
    fold_mean = float(np.mean([concordance_index(g.time, -g.risk, g.event) for _, g in oof.groupby("fold")]))
    return pooled, fold_mean


def within_fold_bootstrap(oofs: Mapping[str, pd.DataFrame], contrasts: Sequence[tuple[str, str]], *, n_boot: int = 1000, seed: int = 20261020) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Percentile CIs from patients resampled within each fold (fitted models fixed)."""
    from lifelines.utils import concordance_index

    def c(o, ix):
        return float(concordance_index(o.time.values[ix], -o.risk_z.values[ix], o.event.values[ix]))

    rng = np.random.default_rng(seed)
    reference = next(iter(oofs.values()))
    groups = [np.flatnonzero(reference.fold.values == k) for k in sorted(reference.fold.unique())]
    draws = [np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups]) for _ in range(n_boot)]
    rows = []
    for name, o in oofs.items():
        pooled, fold_mean = foldz_c_index(o)
        values = [c(o, ix) for ix in draws]
        rows.append({"model": name, "n": len(o), "events": int(o.event.sum()), "pooled_foldz_c": pooled,
                     "ci_low": float(np.percentile(values, 2.5)), "ci_high": float(np.percentile(values, 97.5)), "mean_fold_c": fold_mean})
    deltas = []
    for model, baseline in contrasts:
        a, b = oofs[model], oofs[baseline]
        if not (a.patient.equals(b.patient) and a.fold.equals(b.fold)):
            raise ValueError(f"{model} and {baseline} must share patients and folds")
        full = c(a, np.arange(len(a))) - c(b, np.arange(len(b)))
        diff = np.array([c(a, ix) - c(b, ix) for ix in draws])
        deltas.append({"model": model, "baseline": baseline, "n": len(a), "delta": full,
                       "ci_low": float(np.percentile(diff, 2.5)), "ci_high": float(np.percentile(diff, 97.5)),
                       "p": float(2 * min(np.mean(diff <= 0), np.mean(diff >= 0)))})
    return pd.DataFrame(rows), pd.DataFrame(deltas)


def adjusted_hazard_ratio(oofs: Mapping[str, pd.DataFrame], virtual: str, he_models: Sequence[str], covariates: pd.DataFrame) -> dict[str, Any]:
    """Hazard ratio of the fold-standardized virtual score adjusted for covariates and H&E scores."""
    from lifelines import CoxPHFitter

    z = oofs[virtual][["patient", "time", "event", "risk_z"]].rename(columns={"risk_z": "virtual"})
    for name in he_models:
        z = z.merge(oofs[name][["patient", "risk_z"]].rename(columns={"risk_z": f"he:{name}"}), on="patient")
    z = z.merge(covariates, on="patient").dropna()
    z = z[z.time > 0]
    clinical = [c for c in covariates.columns if c != "patient" and z[c].std() > 0]
    columns = ["time", "event", "virtual", *[f"he:{n}" for n in he_models], *clinical]
    s = CoxPHFitter().fit(z[columns], "time", "event").summary.loc["virtual"]
    return {"virtual": virtual, "adjusted_for": [*he_models, *clinical], "n": len(z), "events": int(z.event.sum()),
            "HR": float(np.exp(s.coef)), "ci_low": float(np.exp(s["coef lower 95%"])), "ci_high": float(np.exp(s["coef upper 95%"])), "p": float(s.p)}


# ----------------------------------------------------------------------------- calibration


def calibration_slope(time: np.ndarray, event: np.ndarray, x: np.ndarray, iterations: int = 50) -> tuple[float, float]:
    """One-variable Cox regression (Breslow ties) by Newton's method; returns slope and SE."""
    order = np.argsort(time, kind="stable")
    t, e, x = np.asarray(time)[order], np.asarray(event)[order].astype(bool), np.asarray(x, float)[order]
    first = np.searchsorted(t, t, side="left")
    beta = 1.0
    hessian = np.nan
    for _ in range(iterations):
        w = np.exp(beta * (x - x.mean()))
        s0, s1, s2 = (np.cumsum(v[::-1])[::-1][first] for v in (w, w * x, w * x * x))
        gradient = (x - s1 / s0)[e].sum()
        hessian = (s2 / s0 - (s1 / s0) ** 2)[e].sum()
        step = gradient / hessian
        beta += step
        if abs(step) < 1e-10:
            break
    return float(beta), float(1 / np.sqrt(hessian))


def survival_from_folds(oof: pd.DataFrame, models: Sequence, grid: np.ndarray) -> np.ndarray:
    """S(t) on ``grid`` for every out-of-fold patient from its training fold's Breslow baseline."""
    s = np.zeros((len(oof), len(grid)))
    for k, group in oof.groupby("fold"):
        cox = models[int(k)][0]
        h = cox.baseline_cumulative_hazard_.iloc[:, 0]
        h0 = np.r_[0.0, h.values][np.searchsorted(h.index.values, grid, side="right")]
        rows = np.flatnonzero(oof.fold.values == k)
        s[rows] = np.exp(-np.outer(np.exp(group.risk.values), h0))
    return s


def kaplan_meier_null(oof: pd.DataFrame, grid: np.ndarray) -> np.ndarray:
    from lifelines import KaplanMeierFitter

    s = np.zeros((len(oof), len(grid)))
    for k in oof.fold.unique():
        train = oof.fold.values != k
        km = KaplanMeierFitter().fit(oof.time.values[train], oof.event.values[train])
        s[oof.fold.values == k] = km.survival_function_at_times(grid).values
    return s


def integrated_brier(time: np.ndarray, event: np.ndarray, survival: np.ndarray, grid: np.ndarray) -> float:
    from sksurv.metrics import integrated_brier_score
    from sksurv.util import Surv

    y = Surv.from_arrays(np.asarray(event).astype(bool), np.asarray(time, float))
    return float(integrated_brier_score(y, y, survival, grid))


def time_grid(time: np.ndarray, event: np.ndarray, n_points: int = 100, lower_quantile: float = 0.05, upper_quantile: float = 0.8) -> np.ndarray:
    """From the 5th percentile of follow-up (or the first event, if later) to the 80th percentile."""
    lower = max(np.asarray(time)[np.asarray(event) == 1].min(), np.quantile(time, lower_quantile))
    return np.linspace(lower, np.quantile(time, upper_quantile), n_points)


def calibration(
    oofs: Mapping[str, pd.DataFrame],
    models: Mapping[str, Sequence],
    contrasts: Sequence[tuple[str, str]],
    *,
    n_boot: int = 2000,
    seed: int = 20261101,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    reference = next(iter(oofs.values()))
    t, e = reference.time.values, reference.event.values.astype(int)
    grid = time_grid(t, e)
    null = integrated_brier(t, e, kaplan_meier_null(reference, grid), grid)
    survival = {name: survival_from_folds(o, models[name], grid) for name, o in oofs.items()}
    rows = []
    for name, o in oofs.items():
        slope, se = calibration_slope(t, e, o.risk.values)
        rows.append({"model": name, "n": len(t), "events": int(e.sum()), "slope": slope, "slope_low": slope - 1.96 * se,
                     "slope_high": slope + 1.96 * se, "ibs": integrated_brier(t, e, survival[name], grid), "ibs_null_km": null,
                     "grid_start": grid[0], "grid_end": grid[-1]})
    rng = np.random.default_rng(seed)
    draws: dict[tuple[str, str], list] = {c: [] for c in contrasts}
    for _ in range(n_boot):
        i = rng.integers(0, len(t), len(t))
        if e[i].sum() < 5:
            continue
        for a, b in contrasts:
            try:
                sa, _ = calibration_slope(t[i], e[i], oofs[a].risk.values[i])
                sb, _ = calibration_slope(t[i], e[i], oofs[b].risk.values[i])
                ia = integrated_brier(t[i], e[i], survival[a][i], grid)
                ib = integrated_brier(t[i], e[i], survival[b][i], grid)
            except ValueError:
                continue
            draws[(a, b)].append((sa - sb, ia - ib))
    by_name = {r["model"]: r for r in rows}
    deltas = []
    for (a, b), values in draws.items():
        v = np.asarray(values)
        deltas.append({"model": a, "baseline": b, "n_boot": len(v),
                       "d_slope": by_name[a]["slope"] - by_name[b]["slope"],
                       "d_slope_low": float(np.quantile(v[:, 0], 0.025)), "d_slope_high": float(np.quantile(v[:, 0], 0.975)),
                       "d_ibs": by_name[a]["ibs"] - by_name[b]["ibs"],
                       "d_ibs_low": float(np.quantile(v[:, 1], 0.025)), "d_ibs_high": float(np.quantile(v[:, 1], 0.975))})
    return pd.DataFrame(rows), pd.DataFrame(deltas)


# ----------------------------------------------------------------------------- pipeline


def _resolve(value: str, source: Path) -> Path:
    p = Path(value).expanduser()
    return p if p.is_absolute() else (source.parent / p).resolve()


def read_folds(spec: Any, source: Path, patients: Sequence[str]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Folds from ``splits_<k>.csv`` files (``train``/``val`` columns) or a CSV with ``patient,fold``."""
    index = pd.Index(list(patients))
    if isinstance(spec, dict) and "split_dir" in spec:
        split_dir = _resolve(spec["split_dir"], source)
        n = int(spec.get("folds", 5))
        id_length = spec.get("patient_id_length")
        folds = []
        for k in range(n):
            s = pd.read_csv(split_dir / f"splits_{k}.csv")
            cut = (lambda v: v.str[:id_length]) if id_length else (lambda v: v)
            train = set(cut(s["train"].dropna().astype(str)))
            test = set(cut(s["val"].dropna().astype(str)))
            folds.append((np.flatnonzero(index.isin(train)), np.flatnonzero(index.isin(test))))
        return folds
    table = pd.read_csv(_resolve(spec if isinstance(spec, str) else spec["csv"], source))
    fold = table.set_index(table["patient"].astype(str))["fold"].reindex(index).to_numpy()
    return [(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in sorted(pd.unique(fold[~pd.isna(fold)]))]


def _cox_stage(config: dict[str, Any], source: Path, out: Path, keep_models: bool = False):
    cfg = config["cox"]
    clinical = pd.read_csv(_resolve(config["data"]["clinical"], source))
    clinical["patient"] = clinical["patient"].astype(str)
    tables = {}
    for name, path in config["data"].get("features", {}).items():
        t = pd.read_csv(_resolve(path, source))
        t["patient"] = t["patient"].astype(str)
        tables[name] = t.set_index("patient")
    embeddings = {}
    for name, path in config["data"].get("he_embeddings", {}).items():
        t = pd.read_csv(_resolve(path, source))
        t["patient"] = t["patient"].astype(str)
        embeddings[name] = t.set_index("patient")
    patients = set(clinical.patient)
    for t in list(tables.values()) + list(embeddings.values()):
        patients &= set(t.index)
    patients = sorted(patients)
    base = clinical.set_index("patient").loc[patients, ["time", "event"]].reset_index()
    folds = read_folds(config["data"]["folds"], source, base.patient)
    oofs, models = {}, {}
    for spec in cfg["models"]:
        frame = base.copy()
        columns: list[str] = []
        if spec.get("features"):
            table = tables[spec["features"]["table"]]
            columns = [spec["features"].get("pattern", "{}").format(m) for m in spec["features"]["markers"]]
            frame = frame.join(table[columns], on="patient")
        emb = embeddings[spec["he"]].loc[patients].to_numpy(float) if spec.get("he") else None
        oof, fitted = cross_validated_cox(
            frame, columns, folds, embedding=emb, penalties=cfg.get("penalties", (0.01, 0.1, 1.0, 10.0)),
            inner_folds=int(cfg.get("inner_folds", 3)), n_components=int(cfg.get("pca_components", 32)),
            seed=int(cfg.get("seed", 20261020)), keep_models=keep_models,
        )
        oofs[spec["name"]] = oof
        models[spec["name"]] = fitted
    pd.concat([o.assign(model=n) for n, o in oofs.items()]).to_csv(out / "cox_oof.csv", index=False)
    return oofs, models, clinical


def run_clinical_analysis(config_path: str | Path, stages: list[str] | None = None, output_dir: str | Path | None = None,
                          overrides: list[str] | None = None, dry_run: bool = False) -> dict[str, Any]:
    source = Path(config_path).expanduser().resolve()
    config, _ = load_experiment_config(source)
    for key, value in parse_overrides(overrides):
        set_dotted(config, key, value)
    if config.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{source}: schema_version must be {SCHEMA_VERSION!r}")
    requested = stages or ["all"]
    selected = list(config.get("stages", STAGES)) if "all" in requested else requested
    unknown = sorted(set(selected) - set(STAGES))
    if unknown:
        raise ValueError(f"Unknown stages {unknown}; expected {list(STAGES)}")
    out = Path(output_dir) if output_dir else _resolve(config.get("output_dir", "outputs/clinical_analysis"), source)
    plan = {"config": str(source), "stages": selected, "output_dir": str(out)}
    if dry_run:
        return {"dry_run": True, **plan}
    out.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore", module="lifelines")
    results = []
    if "compare" in selected:
        cfg = config["compare"]
        frames = {}
        for name, path in cfg["predictions"].items():
            f = pd.read_csv(_resolve(path, source))
            frames[name] = f.groupby("patient_id").agg(time=("event_time", "first"), event=("event_observed", "first"),
                                                       fold=("fold", "first"), risk=("risk", "mean"))
        common = sorted(set.intersection(*[set(f.index) for f in frames.values()]))
        ref = frames[next(iter(frames))].loc[common]
        for name, f in frames.items():
            g = f.loc[common]
            if not (np.allclose(g.time, ref.time) and (g.event == ref.event).all() and (g.fold == ref.fold).all()):
                raise ValueError(f"{name}: patients, outcomes and folds must match the other models")
        summary, deltas = paired_bootstrap(ref.time.to_numpy(float), ref.event.to_numpy(int),
                                           {n: f.loc[common, "risk"].to_numpy(float) for n, f in frames.items()},
                                           cfg.get("baselines", {}), folds=ref.fold.to_numpy(int),
                                           n_boot=int(cfg.get("bootstrap", 10000)), seed=int(cfg.get("seed", 0)))
        summary.to_csv(out / "compare_c_index.csv", index=False)
        deltas.to_csv(out / "compare_delta.csv", index=False)
        results.append({"stage": "compare", "models": len(frames), "patients": len(common)})
    if "cox" in selected or "calibration" in selected:
        oofs, models, clinical = _cox_stage(config, source, out, keep_models="calibration" in selected)
        cfg = config["cox"]
        contrasts = [tuple(c) for c in cfg.get("contrasts", [])]
        if "cox" in selected:
            summary, deltas = within_fold_bootstrap(oofs, contrasts, n_boot=int(cfg.get("bootstrap", 1000)), seed=int(cfg.get("seed", 20261020)))
            summary.to_csv(out / "cox_c_index.csv", index=False)
            deltas.to_csv(out / "cox_delta.csv", index=False)
            adjusted = []
            for spec in cfg.get("adjusted", []):
                covariates = clinical[["patient", *spec["covariates"]]]
                covariates = pd.get_dummies(covariates, columns=[c for c in spec["covariates"] if covariates[c].dtype == object], drop_first=True, dtype=float)
                adjusted.append(adjusted_hazard_ratio(oofs, spec["virtual"], spec.get("he_models", []), covariates))
            if adjusted:
                pd.DataFrame(adjusted).to_csv(out / "cox_adjusted_hr.csv", index=False)
            results.append({"stage": "cox", "models": len(oofs), "patients": int(len(next(iter(oofs.values()))))})
        if "calibration" in selected:
            ccfg = config.get("calibration", {})
            pairs = [tuple(c) for c in ccfg.get("contrasts", contrasts)]
            summary, deltas = calibration(oofs, models, pairs, n_boot=int(ccfg.get("bootstrap", 2000)), seed=int(ccfg.get("seed", 20261101)))
            summary.to_csv(out / "calibration.csv", index=False)
            deltas.to_csv(out / "calibration_delta.csv", index=False)
            results.append({"stage": "calibration", "models": len(oofs)})
    (out / "clinical_analysis_manifest.json").write_text(json.dumps({**plan, "schema_version": SCHEMA_VERSION, "results": results}, indent=2))
    return {**plan, "results": results}
