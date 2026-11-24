from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lifelines")
pytest.importorskip("sksurv")

from heprobench.clinical_analysis import calibration_slope, paired_bootstrap, run_clinical_analysis
from heprobench.clinical_molecular import benjamini_hochberg, matched_gene_percentile

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    out = tmp_path_factory.mktemp("clinical")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "prepare_clinical_demo_data.py"), "--output-dir", str(out),
                    "--analysis-patients", "80"], check=True, capture_output=True)
    return out / "analysis"


def test_paired_bootstrap_identical_models_have_zero_delta():
    rng = np.random.default_rng(0)
    t = rng.exponential(10, 60)
    e = rng.integers(0, 2, 60)
    r = rng.normal(size=60)
    summary, delta = paired_bootstrap(t, e, {"a": r, "b": r.copy()}, {"a": "b"}, n_boot=50)
    assert delta.loc[0, "delta_c_index"] == 0 and delta.loc[0, "ci_low"] == 0 and delta.loc[0, "ci_high"] == 0


def test_calibration_slope_recovers_coefficient():
    rng = np.random.default_rng(1)
    x = rng.normal(size=3000)
    t = rng.exponential(np.exp(-0.7 * x))
    slope, se = calibration_slope(t, np.ones(3000), x)
    assert slope == pytest.approx(0.7, abs=4 * se)


def test_bh_and_percentile():
    q = benjamini_hochberg(np.array([0.01, 0.04, 0.03, 0.5]))
    assert q.tolist() == pytest.approx([0.04, 0.16 / 3, 0.16 / 3, 0.5])
    assert matched_gene_percentile(0.5, np.array([0.1, 0.5, 0.9, 0.2])) == (62.5, 2)


def test_interpretable_cox_and_calibration(synthetic, tmp_path):
    config = json.loads((ROOT / "configs/demo/clinical_analysis/interpretable_cox.json").read_text())
    config["data"] = {
        "clinical": str(synthetic / "SYNA_clinical.csv"),
        "folds": str(synthetic / "SYNA_folds.csv"),
        "features": {"method_a": str(synthetic / "SYNA_method_a_slide_features.csv")},
        "he_embeddings": {"HE": str(synthetic / "SYNA_he_embedding.csv")},
    }
    config["cox"]["bootstrap"] = 20
    config["calibration"]["bootstrap"] = 10
    path = tmp_path / "cox.json"
    path.write_text(json.dumps(config))
    run_clinical_analysis(path, output_dir=tmp_path / "out")
    c = pd.read_csv(tmp_path / "out" / "cox_c_index.csv").set_index("model")
    assert set(c.index) == {"HE", "cell_mean", "HE_cell"}
    assert c.loc["HE_cell", "pooled_foldz_c"] > 0.55
    delta = pd.read_csv(tmp_path / "out" / "cox_delta.csv")
    assert delta.loc[0, "model"] == "HE_cell" and delta.loc[0, "baseline"] == "HE"
    calib = pd.read_csv(tmp_path / "out" / "calibration.csv")
    assert np.isfinite(calib[["slope", "ibs", "ibs_null_km"]].to_numpy()).all()
    assert (tmp_path / "out" / "cox_adjusted_hr.csv").exists()


def test_molecular_associations(synthetic, tmp_path):
    from heprobench.clinical_molecular import main

    config = {
        "raw_dir": str(synthetic / "raw"),
        "features": {c: str(synthetic / f"{c}_method_a_slide_features.csv") for c in ("SYNA", "SYNB")},
        "bootstrap": 20,
        "output_dir": str(tmp_path / "mol"),
    }
    path = tmp_path / "mol.json"
    path.write_text(json.dumps(config))
    main(["--config", str(path)])
    pre = pd.read_csv(tmp_path / "mol" / "prespecified_associations.csv")
    primary = pre[pre.marker != "H&E density"]
    assert len(primary) == 2 * 21
    assert primary.loc[primary.target == "rna:CD3", "rho"].min() > 0.3
    genes = pd.read_csv(tmp_path / "mol" / "matched_gene_percentile.csv")
    assert set(genes.cohort) == {"SYNA", "SYNB", "pooled"}
    assert genes.loc[genes.marker == "CD3", "percentile"].min() > 90
