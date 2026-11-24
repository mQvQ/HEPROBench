from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("xgboost")

from heprobench.biology import neighborhoods as nb
from heprobench.biology import scale as sc
from heprobench.biology import spatial as sp
from heprobench.biology.celltypes import grouped_percentile_ranks, level_kappas
from heprobench.biology.matching import mutual_nearest
from heprobench.biology.pipeline import run_biology
from heprobench.biology.stats import confusion, confusion_metrics, kappa_from_confusion
from heprobench.biology.synthetic import make_config, make_dataset
from heprobench.ranking import overview


def test_kappa_matches_definition():
    truth = np.array([0, 0, 1, 1, 2, 2, 2, -1])
    pred = np.array([0, 1, 1, 1, 2, 2, 0, 2])
    cm = confusion(truth, pred, 3)
    assert cm.sum() == 7
    from sklearn.metrics import cohen_kappa_score

    assert kappa_from_confusion(cm) == pytest.approx(cohen_kappa_score(truth[truth >= 0], pred[truth >= 0]))
    metrics = confusion_metrics(cm, ["a", "b", "c"], min_true=3)
    assert np.isnan(metrics["f1"]["a"]) and metrics["f1"]["c"] == pytest.approx(0.8)


def test_level_kappas_merge_and_subset():
    cm = np.array([[10, 2, 0], [1, 8, 3], [0, 4, 9]])
    levels = level_kappas(cm, ["T", "B", "Tumor"], {"Immune": ["T", "B"], "Tumor": ["Tumor"]}, ["Immune"])
    assert levels["subtype_cells"] == 21
    assert levels["compartment_kappa"] == pytest.approx(kappa_from_confusion(np.array([[21, 3], [4, 9]])))


def test_grouped_ranks_are_within_group():
    frame = pd.DataFrame({"g": ["a", "a", "b", "b"], "m": [1.0, 2.0, 100.0, 50.0]})
    ranks = grouped_percentile_ranks(frame, ["m"], ["g"])
    assert ranks[:, 0].tolist() == [0.5, 1.0, 1.0, 0.5]


def test_windows_and_enrichment_shapes():
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 100, (200, 2))
    labels = (xy[:, 0] > 50).astype(int)
    nn = nb.knn_including_self(xy, 10)
    assert (nn[:, 0] == np.arange(200)).all()
    windows = nb.window_composition(labels, nn, 2)
    assert np.allclose(windows.sum(1), 1)
    pairs = nb.enrichment_pairs(labels, labels, xy, ["left", "right"], n_perm=20, rng=rng)
    same = pairs.set_index("pair").loc["left|left"]
    assert same.gt_log2 > 0 and same.gt_log2 == pytest.approx(same.pr_log2, abs=0.1)


def test_cross_l_csr_close_to_r():
    rng = np.random.default_rng(1)
    xy = rng.uniform(0, 500, (3000, 2))
    a = rng.random(3000) < 0.3
    b = rng.random(3000) < 0.3
    result = sp.cross_l_function(xy, a, b)
    assert np.all(np.abs(result["H"]) < 2.5)
    assert sp.cross_l_error(result, result) == 0.0


def test_niche_rule():
    fractions = np.array([[0.6, 0.1, 0.0], [0.1, 0.6, 0.2], [0.3, 0.3, 0.0], [0.2, 0.3, 0.1]])
    assert sp.label_niches(fractions).tolist() == [1, 2, 3, 0]


def test_scale_side_hits_target_median():
    rng = np.random.default_rng(2)
    xy = rng.uniform(0, 1000, (5000, 2))
    side, median, _, _ = sc.choose_side(xy, 16)
    assert 12 <= median <= 20
    ref = rng.normal(size=(5000, 2))
    result = sc.region_scale_agreement(xy, ref, {"same": ref}, levels=(1, 16))
    assert np.allclose(result[1]["same"], 1) and np.allclose(result[16]["same"], 1)


def test_mutual_nearest_one_to_one():
    ours = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]])
    published = np.array([[0.5, 0.0], [10.4, 0.0], [50.0, 0.0]])
    a, b, d = mutual_nearest(ours, published, radius=2.0)
    assert a.tolist() == [0, 1] and b.tolist() == [0, 1]


def test_biology_pipeline_end_to_end(tmp_path):
    paths = make_dataset(tmp_path / "data")
    config = make_config(paths, tmp_path / "out")
    config_path = tmp_path / "biology.json"
    config_path.write_text(json.dumps(config))
    result = run_biology(config_path)
    assert [r["stage"] for r in result["results"]] == ["celltypes", "enrichment", "spatial", "scale"]
    out = tmp_path / "out"
    summary = pd.read_csv(out / "celltype_summary.csv").set_index("variant")
    assert summary.loc["upper_bound", "region_kappa"] > 0.8
    assert summary.loc["upper_bound", "region_kappa"] > summary.loc["good", "region_kappa"] > summary.loc["poor", "region_kappa"]
    levels = pd.read_csv(out / "celltype_levels.csv").set_index("variant")
    assert {"class_kappa", "compartment_kappa", "subtype_kappa"} <= set(levels.columns)
    cn = pd.read_csv(out / "neighborhood_summary.csv").set_index("variant")
    assert cn.loc["annotated_cell_types", "pooled_kappa"] > cn.loc["poor", "pooled_kappa"]
    enrichment = pd.read_csv(out / "enrichment_summary.csv").set_index("variant")
    assert enrichment.loc["upper_bound", "spearman"] > enrichment.loc["poor", "spearman"]
    assert (out / "cross_l.csv").exists() and (out / "niches_per_region.csv").exists()
    scale = pd.read_csv(out / "scale_summary.csv").set_index("variant")
    assert scale.loc["good", "k=16"] > scale.loc["good", "k=1"]


def test_overview_score_balances_levels():
    rows = []
    for method, (ssim, lpips, pcc) in {"a": (0.9, 0.1, 0.2), "b": (0.5, 0.5, 0.6), "c": (0.7, 0.3, 0.4)}.items():
        for dataset in ("d1", "d2"):
            rows += [dict(method=method, dataset=dataset, metric="ssim", value=ssim),
                     dict(method=method, dataset=dataset, metric="lpips", value=lpips),
                     dict(method=method, dataset=dataset, metric="cell_pcc", value=pcc)]
    result = overview(pd.DataFrame(rows))
    assert result.loc["a", "image_level"] == 1 and result.loc["b", "cell_level"] == 1
    assert result.loc["a", "overview_score"] == result.loc["b", "overview_score"] == 0.5
    assert set(result["overall_rank"]) == {1}
