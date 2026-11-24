"""Config-driven biological evaluation (``python -m heprobench biology``).

Inputs
------
``reference.cells``: one table with every cell of the dataset (all splits):
region, split, cell ID, centroid, measured cell-mean intensities and, where
available, the annotated cell type, the annotated neighborhood and binary
positivity labels (``<marker>_pos``). Column names are configurable.

``predictions``: one table per method with the predicted cell-mean intensities
of test cells. The default format is ``cell_values_test.csv`` written by
``heprobench evaluate`` (columns ``slide_name``, ``global_cell_id``,
``pred_<marker>``); a plain table with marker-named columns is also accepted.
For the marker-defined spatial statistics, predicted positivity is read from
``cell_xgb_predictions_test.csv`` written by the same command.

Stages: ``celltypes`` (classes, compartments, subtypes, composition,
neighborhoods), ``enrichment``, ``spatial`` (cross-type L function and
marker-defined niches) and ``scale``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..experiment import load_experiment_config, parse_overrides, set_dotted
from . import celltypes as ct
from . import neighborhoods as nb
from . import scale as sc
from . import spatial as sp
from .stats import bootstrap_statistic, confusion, confusion_metrics

SCHEMA_VERSION = "heprobench_biology_v1"
STAGES = ("celltypes", "enrichment", "spatial", "scale")
CEILING = "upper_bound"

DEFAULT_COLUMNS = {
    "region": "slide_name",
    "cell_id": "global_cell_id",
    "split": "split",
    "x": "x",
    "y": "y",
    "cell_type": "cell_type",
    "neighborhood": "neighborhood",
}


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default, allow_nan=True))


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    return pd.read_csv(path, low_memory=False)


def load_config(path: str | Path, overrides: list[str] | None = None) -> tuple[dict[str, Any], Path]:
    source = Path(path).expanduser().resolve()
    config, _ = load_experiment_config(source)
    for key, value in parse_overrides(overrides):
        set_dotted(config, key, value)
    if config.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{source}: schema_version must be {SCHEMA_VERSION!r}")
    return config, source


def _resolve(value: str, source: Path) -> Path:
    p = Path(value).expanduser()
    return p if p.is_absolute() else (source.parent / p).resolve()


class Inputs:
    """Reference cells and per-method predicted cells in a common layout."""

    def __init__(self, config: dict[str, Any], source: Path):
        ref_cfg = config["reference"]
        self.columns = {**DEFAULT_COLUMNS, **ref_cfg.get("columns", {})}
        c = self.columns
        frame = _read_table(_resolve(ref_cfg["cells"], source))
        frame = frame.rename(columns={c[k]: k for k in ("region", "cell_id", "split", "x", "y") if c[k] in frame})
        for key in ("region", "cell_id", "split"):
            if key not in frame:
                raise ValueError(f"Reference table lacks the {key!r} column ({c[key]!r})")
        frame["region"] = frame["region"].astype(str)
        frame["cell_id"] = frame["cell_id"].astype(str)
        if c["cell_type"] in frame:
            frame["cell_type"] = frame[c["cell_type"]]
        if c["neighborhood"] in frame:
            frame["neighborhood"] = frame[c["neighborhood"]]
        self.reference = frame
        self.predictions: dict[str, pd.DataFrame] = {}
        self.readouts: dict[str, pd.DataFrame] = {}
        for name, spec in config.get("predictions", {}).items():
            spec = {"cells": spec} if isinstance(spec, str) else spec
            table = _read_table(_resolve(spec["cells"], source))
            fmt = spec.get("format", "heprobench_cell_values")
            if fmt == "heprobench_cell_values":
                table = table.rename(columns={"slide_name": "region", "global_cell_id": "cell_id"})
                markers = [col[5:] for col in table.columns if col.startswith("pred_")]
                table = table[["region", "cell_id"] + [f"pred_{m}" for m in markers]].rename(columns={f"pred_{m}": m for m in markers})
            elif fmt == "table":
                mapping = spec.get("columns", {})
                table = table.rename(columns={mapping.get("region", "region"): "region", mapping.get("cell_id", "cell_id"): "cell_id"})
            else:
                raise ValueError(f"Unknown prediction format {fmt!r}")
            table["region"] = table["region"].astype(str)
            table["cell_id"] = table["cell_id"].astype(str)
            self.predictions[name] = table
            if spec.get("readout"):
                readout = _read_table(_resolve(spec["readout"], source))
                readout = readout.rename(columns={"slide_name": "region", "global_cell_id": "cell_id"})
                readout["region"] = readout["region"].astype(str)
                readout["cell_id"] = readout["cell_id"].astype(str)
                self.readouts[name] = readout


# ---------------------------------------------------------------------------- cell types


def _region_arrays(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {region: g for region, g in frame.groupby("region", sort=True)}


def run_celltypes(config: dict[str, Any], inputs: Inputs, out: Path) -> dict[str, Any]:
    cfg = config["cell_types"]
    markers = list(cfg["markers"])
    classes = ct.ClassSet(cfg["classes"], cfg.get("excluded", []))
    names = classes.names
    k = len(names)
    rank_groups = list(cfg.get("rank_groups", ["split", "region"]))
    min_region = int(cfg.get("min_region_cells", 200))
    min_true = int(cfg.get("min_true", 20))
    n_boot = int(cfg.get("bootstrap", 1000))
    n_perm = int(cfg.get("permutations", 20))
    rng = np.random.default_rng(int(cfg.get("seed", 20261121)))

    ref = inputs.reference.copy()
    finite = np.isfinite(ref[markers].to_numpy(float)).all(1)
    ref = ref[finite].reset_index(drop=True)
    if "cell_type" not in ref:
        raise ValueError("cell type evaluation needs an annotated cell_type column")
    annotated = ref["cell_type"].notna().to_numpy()
    ref["cls"] = np.where(annotated, classes.encode(ref["cell_type"]), -2)

    # Training and validation features: ranks over all finite cells of each group.
    train_valid = ref[ref["split"].isin(["train", "valid"])].copy()
    ranks = ct.grouped_percentile_ranks(train_valid, markers, rank_groups)
    keep = train_valid["cls"].to_numpy() >= 0
    split = train_valid["split"].to_numpy()
    x_train, y_train = ranks[keep & (split == "train")], train_valid["cls"].to_numpy()[keep & (split == "train")]
    x_valid, y_valid = ranks[keep & (split == "valid")], train_valid["cls"].to_numpy()[keep & (split == "valid")]
    model = ct.train_classifier(x_train, y_train, x_valid, y_valid, cfg.get("classifier"))
    model.get_booster().save_model(str(out / "classifier.json"))
    valid_metrics = confusion_metrics(confusion(y_valid, model.predict(x_valid), k), names, min_true)
    majority = int(np.bincount(y_train, minlength=k).argmax())

    # Neighborhood centroids from annotated cell types of training cells.
    cn_cfg = config.get("neighborhoods")
    cn_names: list[str] = []
    if cn_cfg and "neighborhood" in ref:
        cn_names = list(cn_cfg["kept"])
        cn_lookup = {n: i for i, n in enumerate(cn_names)}
        ref["cn"] = ref["neighborhood"].map(cn_lookup).fillna(-1).astype(int)
    window_k = int((cn_cfg or {}).get("k", 10))

    regions: dict[str, dict[str, Any]] = {}
    for region, g in ref[annotated].groupby("region", sort=True):
        entry = {
            "split": str(g["split"].iloc[0]),
            "cell_id": g["cell_id"].to_numpy(),
            "cls": g["cls"].to_numpy(),
        }
        if cn_names:
            entry["cn"] = g["cn"].to_numpy()
            entry["nn"] = nb.knn_including_self(g[["x", "y"]].to_numpy(float), window_k)
        regions[region] = entry

    centroids = None
    if cn_names:
        windows, labels = [], []
        for entry in regions.values():
            if entry["split"] != "train":
                continue
            w = nb.window_composition(entry["cls"], entry["nn"], k)
            sel = (entry["cls"] >= 0) & (entry["cn"] >= 0)
            windows.append(w[sel])
            labels.append(entry["cn"][sel])
        windows_all, labels_all = np.vstack(windows), np.concatenate(labels)
        centroids = nb.neighborhood_centroids(windows_all, labels_all, len(cn_names))
        cn_majority = int(np.bincount(labels_all, minlength=len(cn_names)).argmax())
        _write_json(out / "neighborhood_centroids.json", {"columns": names, "names": cn_names, "centroids": centroids})

    predicted_regions = set.intersection(*[set(t["region"]) for t in inputs.predictions.values()]) if inputs.predictions else set()
    test_regions = sorted(r for r, e in regions.items() if e["split"] == "test" and r in predicted_regions)
    eligible = [r for r in test_regions if (regions[r]["cls"] >= 0).sum() >= min_region]
    if not eligible:
        raise ValueError(f"No test region has at least {min_region} annotated cells")

    test_ref = ref[ref["split"] == "test"]

    def labels_for(prediction: pd.DataFrame) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Predicted and upper-bound labels for the annotated cells of every eligible region."""
        merged = prediction.merge(test_ref[["region", "cell_id"] + [*markers, *[c for c in rank_groups if c not in ("region",)]]],
                                  on=["region", "cell_id"], suffixes=("_pred", ""))
        pred_values = merged[[f"{m}_pred" for m in markers]].to_numpy(float)
        meas_values = merged[markers].to_numpy(float)
        ok = np.isfinite(pred_values).all(1) & np.isfinite(meas_values).all(1)
        merged = merged[ok].reset_index(drop=True)
        group_frame = merged.copy()
        pred_frame = group_frame.copy()
        pred_frame[markers] = pred_values[ok]
        rx = ct.grouped_percentile_ranks(pred_frame, markers, rank_groups)
        ry = ct.grouped_percentile_ranks(group_frame, markers, rank_groups)
        px, py = model.predict(rx), model.predict(ry)
        predicted, upper = {}, {}
        for region in eligible:
            rows = np.flatnonzero(merged["region"].to_numpy() == region)
            index = pd.Index(merged["cell_id"].to_numpy()[rows])
            pos = index.get_indexer(regions[region]["cell_id"])
            predicted[region] = np.where(pos >= 0, px[rows][np.clip(pos, 0, None)], -1)
            upper[region] = np.where(pos >= 0, py[rows][np.clip(pos, 0, None)], -1)
        return predicted, upper

    truth = {r: regions[r]["cls"] for r in eligible}
    cn_truth = {r: np.where(regions[r]["cls"] >= 0, regions[r]["cn"], -1) for r in eligible} if cn_names else {}

    def cn_labels(labels: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        out_labels = {}
        for region in eligible:
            lab = np.where(regions[region]["cls"] >= 0, labels[region], -1)
            out_labels[region] = nb.assign_neighborhood(nb.window_composition(lab, regions[region]["nn"], k), centroids)
        return out_labels

    rows, f1_rows, region_rows, level_rows, cn_rows, cn_f1_rows = [], [], [], [], [], []
    confusions: dict[str, Any] = {}
    compartments = cfg.get("compartments")
    subtype_groups = cfg.get("subtype_compartments")

    def evaluate_variant(name: str, labels: dict[str, np.ndarray], controls: bool = True) -> None:
        summary, per_class, cms = ct.summarize_labels(truth, labels, names, rng=rng, n_boot=n_boot, min_true=min_true)
        rho, rho_mean = ct.composition_spearman(truth, labels, names)
        row = {"variant": name, **summary, "composition_rho_mean": rho_mean, **{f"rho[{c}]": v for c, v in rho.items()}}
        if controls and n_perm:
            perm = [ct.summarize_labels(truth, ct.permute_within_regions(truth, labels, rng), names, rng=rng, n_boot=0, min_true=min_true)[0] for _ in range(n_perm)]
            for key in ("region_kappa", "pooled_kappa", "pooled_macro_f1"):
                row[f"perm_{key}"] = float(np.nanmean([p[key] for p in perm]))
        rows.append(row)
        f1_rows.append({"variant": name, **{c: v["f1"] for c, v in per_class.items()}})
        pooled_cm = sum(cms.values())
        confusions[f"celltype|{name}"] = pooled_cm
        level_rows.append({"variant": name, **ct.level_kappas(pooled_cm, names, compartments, subtype_groups)})
        for region, cm in cms.items():
            m = confusion_metrics(cm, names, min_true)
            region_rows.append({"variant": name, "region": region, "kappa": m["kappa"], "macro_f1": m["macro_f1"], "n_cells": m["n"]})
        if cn_names:
            labels_cn = cn_labels(labels)
            summary_cn, per_cn, cms_cn = ct.summarize_labels(cn_truth, labels_cn, cn_names, rng=rng, n_boot=n_boot, min_true=min_true)
            cn_row = {"variant": name, **summary_cn}
            if controls and n_perm:
                perm = [ct.summarize_labels(cn_truth, cn_labels(ct.permute_within_regions(truth, labels, rng)), cn_names, rng=rng, n_boot=0, min_true=min_true)[0] for _ in range(n_perm)]
                for key in ("region_kappa", "pooled_kappa", "pooled_macro_f1"):
                    cn_row[f"perm_{key}"] = float(np.nanmean([p[key] for p in perm]))
            cn_rows.append(cn_row)
            cn_f1_rows.append({"variant": name, **{c: v["f1"] for c, v in per_cn.items()}})
            confusions[f"neighborhood|{name}"] = sum(cms_cn.values())

    if cn_names:
        annotated_cn, per_cn, _ = ct.summarize_labels(cn_truth, cn_labels(truth), cn_names, rng=rng, n_boot=n_boot, min_true=min_true)
        cn_rows.append({"variant": "annotated_cell_types", **annotated_cn})
        cn_f1_rows.append({"variant": "annotated_cell_types", **{c: v["f1"] for c, v in per_cn.items()}})
        majority_cn = {r: np.full(len(regions[r]["cls"]), cn_majority) for r in eligible}
        cn_rows.append({"variant": f"majority ({cn_names[cn_majority]})",
                        **ct.summarize_labels(cn_truth, majority_cn, cn_names, rng=rng, n_boot=0, min_true=min_true)[0]})
    majority_labels = {r: np.full(len(regions[r]["cls"]), majority) for r in eligible}
    rows.append({"variant": f"majority ({names[majority]})", **ct.summarize_labels(truth, majority_labels, names, rng=rng, n_boot=0, min_true=min_true)[0]})

    ceiling_labels = None
    identical_ceiling = {}
    for method, prediction in inputs.predictions.items():
        predicted, upper = labels_for(prediction)
        if ceiling_labels is None:
            ceiling_labels = upper
            _labels_cache[CEILING] = upper
            evaluate_variant(CEILING, upper)
        else:
            identical_ceiling[method] = bool(all(np.array_equal(upper[r], ceiling_labels[r]) for r in eligible))
        evaluate_variant(method, predicted)
        _labels_cache[method] = predicted

    pd.DataFrame(rows).to_csv(out / "celltype_summary.csv", index=False)
    pd.DataFrame(f1_rows).to_csv(out / "celltype_f1_per_class.csv", index=False)
    pd.DataFrame(region_rows).to_csv(out / "celltype_per_region.csv", index=False)
    pd.DataFrame(level_rows).to_csv(out / "celltype_levels.csv", index=False)
    if cn_names:
        pd.DataFrame(cn_rows).to_csv(out / "neighborhood_summary.csv", index=False)
        pd.DataFrame(cn_f1_rows).to_csv(out / "neighborhood_f1.csv", index=False)
    report = {
        "classes": names,
        "neighborhoods": cn_names,
        "eligible_regions": eligible,
        "classifier": {
            "n_train": int(len(y_train)),
            "n_valid": int(len(y_valid)),
            "best_iteration": int(getattr(model, "best_iteration", -1) or -1),
            "valid_kappa": valid_metrics["kappa"],
            "majority_class": names[majority],
        },
        "upper_bound_identical_across_methods": identical_ceiling,
        "confusion": confusions,
    }
    _write_json(out / "celltype_report.json", report)
    _state["regions"] = regions
    _state["eligible"] = eligible
    _state["names"] = names
    return {"stage": "celltypes", "eligible_regions": len(eligible), "outputs": str(out)}


# Labels produced by the celltypes stage, reused by the enrichment stage in the same run.
_labels_cache: dict[str, dict[str, np.ndarray]] = {}
_state: dict[str, Any] = {}


def run_enrichment(config: dict[str, Any], inputs: Inputs, out: Path) -> dict[str, Any]:
    if not _labels_cache:
        raise ValueError("The enrichment stage runs after the celltypes stage in the same invocation")
    cfg = config.get("enrichment", {})
    regions, eligible, names = _state["regions"], _state["eligible"], _state["names"]
    rng = np.random.default_rng(int(cfg.get("seed", 20261121)))
    ref = inputs.reference
    first = next(iter(inputs.predictions.values()))
    rows = []
    for region in eligible:
        entry = regions[region]
        present = pd.Index(first.loc[first.region == region, "cell_id"])
        keep = present.get_indexer(entry["cell_id"]) >= 0
        region_xy = ref.loc[ref.region == region].set_index("cell_id")[["x", "y"]]
        xy = region_xy.loc[entry["cell_id"][keep]].to_numpy(float)
        excluded = len(names)
        reference_labels = np.where(entry["cls"][keep] >= 0, entry["cls"][keep], excluded)
        variants = {}
        for variant, labels in _labels_cache.items():
            predicted = np.where(reference_labels == excluded, excluded, labels[region][keep])
            variants[variant] = np.where(predicted < 0, excluded, predicted)
        pairs = nb.region_enrichment(
            reference_labels, variants, xy, names,
            k=int(cfg.get("k", 10)), n_perm=int(cfg.get("permutations", 1000)), rng=rng,
            min_cells=int(cfg.get("min_cells", 10)), min_expected=float(cfg.get("min_expected", 5)),
        )
        pairs.insert(1, "region", region)
        rows.append(pairs)
    pairs = pd.concat(rows, ignore_index=True)
    pairs.to_csv(out / "enrichment_pairs.csv", index=False)
    per_region, summary = [], []
    for variant, frame in pairs.groupby("variant", sort=False):
        reg = pd.DataFrame([{"variant": variant, "region": r, **nb.enrichment_region_summary(q)} for r, q in frame.groupby("region")])
        per_region.append(reg)
        spearman = bootstrap_statistic(reg.spearman, rng)
        ratio = bootstrap_statistic(reg.ratio, rng, np.median)
        summary.append({
            "variant": variant,
            "n_regions": len(reg),
            "spearman": spearman[0],
            "spearman_ci": spearman[1:3],
            "strength_ratio": ratio[0],
            "strength_ratio_ci": ratio[1:3],
            "strength_ratio_pair_means": nb.pooled_strength_ratio(frame),
            "sign_agreement": float(np.nanmean(reg.sign_agree)),
            "mae": float(np.nanmean(reg.mae)),
            "null_mae": float(np.nanmean(reg.null_mae)),
        })
    pd.concat(per_region).to_csv(out / "enrichment_per_region.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "enrichment_summary.csv", index=False)
    return {"stage": "enrichment", "variants": len(summary), "outputs": str(out)}


def run_spatial(config: dict[str, Any], inputs: Inputs, out: Path) -> dict[str, Any]:
    cfg = config["spatial"]
    markers = list(cfg["markers"])  # primary marker first, then immune markers
    mpp = float(cfg["pixel_size_um"])
    radii = cfg.get("radii_um", list(range(5, 51, 5)))
    niche_k = int(cfg.get("niche_k", 8))
    min_cells = int(cfg.get("min_cells", 10))
    ref = inputs.reference[inputs.reference["split"] == "test"]
    pos_cols = [f"{m}_pos" for m in markers]
    missing = [c for c in pos_cols if c not in ref]
    if missing:
        raise ValueError(f"Reference table lacks positivity labels {missing}")
    crossl_rows, niche_rows = [], []
    for method, readout in inputs.readouts.items():
        prob_cols = [f"prob_{m}" for m in markers]
        merged = ref.merge(readout[["region", "cell_id"] + prob_cols], on=["region", "cell_id"])
        for region, g in merged.groupby("region", sort=True):
            if len(g) < 3:
                continue
            xy = g[["x", "y"]].to_numpy(float) * mpp
            y_ref = g[pos_cols].to_numpy().astype(bool)
            y_pred = g[prob_cols].to_numpy(float) >= float(cfg.get("threshold", 0.5))
            for j, marker in enumerate(markers[1:], start=1):
                a = sp.cross_l_function(xy, y_ref[:, 0], y_ref[:, j], radii)
                b = sp.cross_l_function(xy, y_pred[:, 0], y_pred[:, j], radii)
                crossl_rows.append({"method": method, "region": region, "marker_a": markers[0], "marker_b": marker,
                                    "mean_abs_H_difference_um": sp.cross_l_error(a, b, min_cells)})
            niche_ref, _ = sp.marker_niches(xy, y_ref, niche_k)
            niche_pred, _ = sp.marker_niches(xy, y_pred, niche_k)
            cm = confusion(niche_ref, niche_pred, 4)
            m = confusion_metrics(cm, sp.NICHE_NAMES, 1)
            majority = np.bincount(niche_ref, minlength=4).max() / len(niche_ref)
            niche_rows.append({"method": method, "region": region, "n_cells": len(g), "accuracy": m["accuracy"], "kappa": m["kappa"], "majority_accuracy": majority})
    pd.DataFrame(crossl_rows).to_csv(out / "cross_l.csv", index=False)
    pd.DataFrame(niche_rows).to_csv(out / "niches_per_region.csv", index=False)
    summary = (pd.DataFrame(niche_rows).groupby("method")[["accuracy", "kappa", "majority_accuracy"]].mean().reset_index()
               if niche_rows else pd.DataFrame())
    if crossl_rows:
        cl = pd.DataFrame(crossl_rows).groupby(["method", "marker_b"])["mean_abs_H_difference_um"].mean().unstack()
        cl.columns = [f"crossL_error[{c}]" for c in cl.columns]
        summary = summary.merge(cl.reset_index(), on="method", how="outer") if len(summary) else cl.reset_index()
    summary.to_csv(out / "spatial_summary.csv", index=False)
    return {"stage": "spatial", "methods": len(inputs.readouts), "outputs": str(out)}


def run_scale(config: dict[str, Any], inputs: Inputs, out: Path) -> dict[str, Any]:
    cfg = config.get("scale", {})
    levels = [int(k) for k in cfg.get("levels", sc.DEFAULT_LEVELS)]
    nuclear = set(cfg.get("exclude_markers", ["DAPI", "HOECHST2", "DRAQ5", "DNA1"]))
    ref = inputs.reference[inputs.reference["split"] == "test"]
    common = None
    for table in inputs.predictions.values():
        cols = {c for c in table.columns if c not in ("region", "cell_id")}
        common = cols if common is None else common & cols
    markers = cfg.get("markers") or sorted(m for m in common if m in ref.columns and m not in nuclear)
    # Same cells for every method: intersection of the predicted cell sets.
    keys = None
    for table in inputs.predictions.values():
        k = set(zip(table.region, table.cell_id))
        keys = k if keys is None else keys & k
    ref = ref[[(r, c) in keys for r, c in zip(ref.region, ref.cell_id)]]
    rows = []
    for region, g in ref.groupby("region", sort=True):
        if len(g) < int(cfg.get("min_region_cells", 50)):
            continue
        preds = {}
        for method, table in inputs.predictions.items():
            t = table[table.region == region].set_index("cell_id").loc[g.cell_id, markers].to_numpy(float)
            preds[method] = t
        reference = g[markers].to_numpy(float)
        ok = np.isfinite(reference).all(1) & np.all([np.isfinite(p).all(1) for p in preds.values()], axis=0)
        result = sc.region_scale_agreement(
            g[["x", "y"]].to_numpy(float)[ok], reference[ok], {m: p[ok] for m, p in preds.items()},
            levels=levels, region_key=region, n_perm=int(cfg.get("permutations", 3)),
            seed=int(cfg.get("seed", 20261121)), min_tiles=int(cfg.get("min_tiles", 10)),
        )
        for k, variants in result.items():
            for variant, r in variants.items():
                for marker, value in zip(markers, r):
                    rows.append({"region": region, "level": k, "variant": variant, "marker": marker, "pearson": value})
    long = pd.DataFrame(rows)
    long.to_csv(out / "scale_per_region.csv", index=False)
    summary = (long.groupby(["variant", "level", "marker"]).pearson.mean().groupby(["variant", "level"]).mean().unstack("level"))
    summary.columns = [f"k={c}" for c in summary.columns]
    summary.reset_index().to_csv(out / "scale_summary.csv", index=False)
    return {"stage": "scale", "markers": len(markers), "outputs": str(out)}


RUNNERS = {"celltypes": run_celltypes, "enrichment": run_enrichment, "spatial": run_spatial, "scale": run_scale}


def run_biology(config_path: str | Path, stages: list[str] | None = None, output_dir: str | Path | None = None,
                overrides: list[str] | None = None, dry_run: bool = False,
                methods: list[str] | None = None) -> dict[str, Any]:
    config, source = load_config(config_path, overrides)
    if methods:
        available = config.get("predictions", {})
        unknown = [name for name in methods if name not in available]
        if unknown:
            raise ValueError(f"Methods {unknown} are not in 'predictions' of {source}; available: {sorted(available)}")
        config["predictions"] = {name: available[name] for name in methods}
    requested = stages or ["all"]
    selected = list(config.get("stages", STAGES)) if "all" in requested else requested
    unknown = sorted(set(selected) - set(STAGES))
    if unknown:
        raise ValueError(f"Unknown biology stages {unknown}; expected {list(STAGES)}")
    out = Path(output_dir) if output_dir else _resolve(config.get("output_dir", "outputs/biology"), source)
    plan = {"config": str(source), "stages": selected, "methods": list(config.get("predictions", {})), "output_dir": str(out)}
    if dry_run:
        return {"dry_run": True, **plan}
    out.mkdir(parents=True, exist_ok=True)
    _labels_cache.clear()
    _state.clear()
    inputs = Inputs(config, source)
    results = [RUNNERS[stage](config, inputs, out) for stage in selected]
    _write_json(out / "biology_manifest.json", {**plan, "schema_version": SCHEMA_VERSION, "results": results})
    return {**plan, "results": results}
