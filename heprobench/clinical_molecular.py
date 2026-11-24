"""Molecular consistency of virtual markers in TCGA (``python -m heprobench molecular``).

Inputs (all public, TCGA PanCanAtlas files on the GDC):

* ``EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.tsv`` (batch-corrected RNA-seq);
* ``TCGA.Kallisto.fullIDs.cibersort.relative.tsv`` (CIBERSORT relative fractions);
* ``TCGA_mastercalls.abs_tables_JSedit.fixed.txt`` (ABSOLUTE purity);
* ``TCGA_all_leuk_estimate.masked.20170107.tsv`` (methylation-derived leukocyte fraction);
* per cohort, a slide-level table of virtual-marker features
  (``patient``, ``slide``, ``grid__mean__<marker>``, ..., ``n_cells_detected``, ``n_patches``).

Only primary-tumour samples (sample type ``01``) are used, averaged per patient.
RNA is ``log2(max(x, 0) + 1)``.

Analyses
--------
``prespecified``: Spearman correlation of each virtual marker with its matched
mRNA, with the CIBERSORT estimate of the matching immune cells, and of
Pan-CK with purity (+) and leukocyte fraction (−), CD3 and CD8 with leukocyte
fraction (+); patient-bootstrap 95% CI; Benjamini–Hochberg correction across
all prespecified tests of one method. The H&E cell density (nuclei per patch)
is reported against the same targets as a reference.

``all_genes``: Spearman correlation of each virtual marker with every expressed
gene of the cohort (no missing value, median ``log2(x+1)`` above 1, non-zero
variance) and the percentile of the matched gene among the other expressed
genes (share with a lower correlation, ties counted half). A pooled analysis
standardizes every variable within each cohort and uses the genes expressed in
all cohorts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

MARKERS = ["CD8A", "CD3", "CD20", "CD68", "CD163", "PD-L1", "PD-1", "FOXP3", "CD66B", "PANCK"]
GENES = {
    "CD8A": ["CD8A"], "CD3": ["CD3E"], "CD20": ["MS4A1"], "CD68": ["CD68"], "CD163": ["CD163"], "PD-L1": ["CD274"],
    "PD-1": ["PDCD1"], "FOXP3": ["FOXP3"], "CD66B": ["CEACAM8"], "PANCK": ["KRT8", "KRT18", "KRT19"],
}
CIBERSORT = {
    "CD8A": ["T.cells.CD8"],
    "CD3": ["T.cells.CD8", "T.cells.CD4.naive", "T.cells.CD4.memory.resting", "T.cells.CD4.memory.activated",
            "T.cells.follicular.helper", "T.cells.regulatory..Tregs.", "T.cells.gamma.delta"],
    "CD20": ["B.cells.naive", "B.cells.memory"],
    "CD68": ["Macrophages.M0", "Macrophages.M1", "Macrophages.M2"],
    "CD163": ["Macrophages.M2"],
    "FOXP3": ["T.cells.regulatory..Tregs."],
    "CD66B": ["Neutrophils"],
}
EXTRA_PAIRS = [("PANCK", "purity", +1), ("PANCK", "leuk", -1), ("CD3", "leuk", +1), ("CD8A", "leuk", +1)]
FEATURE = "grid__mean__{}"


def _primary(ids: pd.Series) -> pd.Series:
    return ids.str[13:15] == "01"


def read_rna(path: Path, genes: Sequence[str] | None = None) -> pd.DataFrame:
    """Patient-level log2(x+1) expression of primary tumours (patients x genes).

    Gene symbols ``?`` are dropped; duplicated symbols are averaged.
    """
    with open(path) as handle:
        header = [h.strip('"') for h in handle.readline().rstrip("\n").split("\t")]
    columns = [h for h in header[1:] if h[13:15] == "01"]
    raw = pd.read_csv(path, sep="\t", usecols=[header[0], *columns], index_col=0, na_values=["NA", "NaN", ""])
    raw.index = raw.index.astype(str).str.strip('"').str.split("|").str[0]
    raw = raw[raw.index != "?"]
    if genes is not None:
        raw = raw[raw.index.isin(list(genes))]
    raw = raw.apply(pd.to_numeric, errors="coerce")
    duplicated = raw.index.duplicated(keep=False)
    if duplicated.any():  # average duplicated symbols; a missing value stays missing
        merged = raw[duplicated].groupby(level=0).apply(lambda block: pd.Series(np.mean(block.to_numpy(), 0), index=block.columns))
        raw = pd.concat([raw[~duplicated], merged]).sort_index()
    expr = np.log2(raw.clip(lower=0) + 1).T
    expr["patient"] = expr.index.str[:12]
    return expr.groupby("patient").mean().astype(float)


def build_reference_table(raw_dir: str | Path) -> pd.DataFrame:
    """Matched mRNA, CIBERSORT, purity and leukocyte fraction per patient."""
    raw_dir = Path(raw_dir)
    genes = sorted({g for v in GENES.values() for g in v})
    rna = read_rna(raw_dir / "EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.tsv", genes)
    cib = pd.read_csv(raw_dir / "TCGA.Kallisto.fullIDs.cibersort.relative.tsv", sep="\t")
    cib["SampleID"] = cib["SampleID"].str.replace(".", "-", regex=False)
    cib = cib[_primary(cib["SampleID"])]
    cib["patient"] = cib["SampleID"].str[:12]
    cib = cib.drop(columns=["SampleID", "CancerType"]).groupby("patient").mean(numeric_only=True)
    leuk = pd.read_csv(raw_dir / "TCGA_all_leuk_estimate.masked.20170107.tsv", sep="\t", header=None, names=["ct", "sample", "leuk"])
    leuk = leuk[_primary(leuk["sample"])]
    leuk = leuk.assign(patient=leuk["sample"].str[:12]).groupby("patient")["leuk"].mean()
    absolute = pd.read_csv(raw_dir / "TCGA_mastercalls.abs_tables_JSedit.fixed.txt", sep="\t")
    absolute = absolute[(absolute["call status"] == "called") & _primary(absolute["sample"])]
    purity = absolute.assign(patient=absolute["sample"].str[:12]).groupby("patient")["purity"].mean()
    return reference_from_tables(rna, cib, leuk, purity)


def reference_from_tables(rna: pd.DataFrame, cibersort: pd.DataFrame, leuk: pd.Series, purity: pd.Series) -> pd.DataFrame:
    index = sorted(set(rna.index) | set(cibersort.index) | set(leuk.index))
    mol = pd.DataFrame(index=pd.Index(index, name="patient"))
    for marker, genes in GENES.items():
        if all(g in rna for g in genes):
            mol[f"rna:{marker}"] = rna[genes].mean(1).reindex(mol.index)
    for marker, cells in CIBERSORT.items():
        if all(c in cibersort for c in cells):
            mol[f"cib:{marker}"] = cibersort[cells].sum(1).reindex(mol.index)
    mol["leuk"] = leuk.reindex(mol.index)
    mol["purity"] = purity.reindex(mol.index)
    return mol


def patient_features(slide_table: pd.DataFrame) -> pd.DataFrame:
    """Primary-tumour slides averaged per patient; adds H&E density (nuclei per patch)."""
    t = slide_table[slide_table["slide"].astype(str).str[13:15] == "01"].copy()
    t["density"] = t["n_cells_detected"] / t["n_patches"]
    return t.groupby("patient")[list(t.select_dtypes("number").columns)].mean()


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    order = np.argsort(p)
    n = len(p)
    q = np.empty_like(p)
    q[order] = np.minimum.accumulate((p[order] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)


def prespecified(features: Mapping[str, pd.DataFrame], reference: pd.DataFrame, *, markers: Sequence[str] = MARKERS,
                 n_boot: int = 1000, seed: int = 20261021, min_patients: int = 20) -> pd.DataFrame:
    """All prespecified tests of one method over cohorts, with BH q-values across them."""
    rng = np.random.default_rng(seed)
    pairs = []
    for m in markers:
        pairs.append((m, f"rna:{m}", +1))
        if m in CIBERSORT:
            pairs.append((m, f"cib:{m}", +1))
    pairs += [p for p in EXTRA_PAIRS if p[0] in markers]
    rows = []
    for cohort, pf in features.items():
        joined = pf.join(reference, how="inner")
        for marker, target, sign in pairs:
            column = FEATURE.format(marker)
            if column not in joined or target not in joined:
                continue
            z = joined[[column, target]].dropna()
            if len(z) < min_patients or z[column].std() == 0:
                continue
            result = spearmanr(z[column], z[target])
            x, y = z[column].to_numpy(), z[target].to_numpy()
            idx = rng.integers(0, len(x), (n_boot, len(x)))
            boot = [spearmanr(x[i], y[i]).statistic for i in idx]
            rows.append({"cohort": cohort, "marker": marker, "target": target, "expected_sign": sign, "n": len(z),
                         "rho": float(result.statistic), "ci_low": float(np.nanpercentile(boot, 2.5)),
                         "ci_high": float(np.nanpercentile(boot, 97.5)), "p": float(result.pvalue),
                         "sign_ok": bool(np.sign(result.statistic) == sign)})
        if "density" in joined:
            for marker, target, _ in pairs:
                if target in joined:
                    z = joined[["density", target]].dropna()
                    if len(z) >= min_patients:
                        r = spearmanr(z["density"], z[target])
                        rows.append({"cohort": cohort, "marker": "H&E density", "target": target, "n": len(z),
                                     "rho": float(r.statistic), "p": float(r.pvalue), "reference": True})
    table = pd.DataFrame(rows)
    primary = table["marker"] != "H&E density"
    table.loc[primary, "q_bh"] = benjamini_hochberg(table.loc[primary, "p"].to_numpy())
    return table


def _zrank(x: np.ndarray) -> np.ndarray:
    r = rankdata(x, axis=0)
    r = r - r.mean(0)
    return r / np.sqrt((r**2).mean(0))


def matched_gene_percentile(rho_matched: float, rho_others: np.ndarray) -> tuple[float, int]:
    lower = np.sum(rho_others < rho_matched)
    equal = np.sum(rho_others == rho_matched)
    return 100.0 * (lower + 0.5 * equal) / len(rho_others), int(np.sum(rho_others > rho_matched)) + 1


def expressed_genes(expression: pd.DataFrame, min_median: float = 1.0) -> np.ndarray:
    ok = expression.notna().all(0) & (expression.median(0) > min_median) & (expression.std(0) > 0)
    return np.asarray(expression.columns[ok])


def all_gene_analysis(features: Mapping[str, pd.DataFrame], expression: pd.DataFrame, *, markers: Sequence[str] = MARKERS,
                      min_median: float = 1.0) -> pd.DataFrame:
    """Per cohort and pooled: Spearman of each virtual marker with every expressed gene; matched-gene percentile."""
    rows = []
    pooled_x, pooled_g, pooled_t = [], [], []
    common_genes = None
    per_cohort = {}
    for cohort, pf in features.items():
        patients = sorted(set(pf.index) & set(expression.index))
        expr = expression.loc[patients]
        genes = expressed_genes(expr, min_median)
        per_cohort[cohort] = (patients, expr, genes)
        common_genes = set(genes) if common_genes is None else common_genes & set(genes)
    for cohort, (patients, expr, genes) in per_cohort.items():
        pf = features[cohort].loc[patients]
        ranked_genes = _zrank(expr[genes].to_numpy(float))
        for marker in markers:
            column = FEATURE.format(marker)
            if column not in pf:
                continue
            x = _zrank(pf[[column]].to_numpy(float))[:, 0]
            rho = x @ ranked_genes / len(x)
            target = expr[GENES[marker]].mean(1).to_numpy(float)
            ok = np.isfinite(target)
            matched = float(spearmanr(pf[column].to_numpy(float)[ok], target[ok]).statistic)
            comparators = ~np.isin(genes, GENES[marker])
            pct, rank = matched_gene_percentile(matched, rho[comparators])
            rows.append({"cohort": cohort, "marker": marker, "gene": "+".join(GENES[marker]), "n": int(ok.sum()), "rho": matched,
                         "percentile": pct, "rank": rank, "n_genes": int(len(genes)),
                         "gene_expressed": all(g in set(genes) for g in GENES[marker])})
    if len(per_cohort) > 1:
        genes = np.array(sorted(common_genes))
        blocks = {m: ([], [], []) for m in markers}
        for cohort, (patients, expr, _) in per_cohort.items():
            pf = features[cohort].loc[patients]
            for m in markers:
                column = FEATURE.format(m)
                if column not in pf:
                    continue
                zs = lambda a: (a - np.nanmean(a, 0)) / np.nanstd(a, 0)
                blocks[m][0].append(zs(pf[column].to_numpy(float)))
                blocks[m][1].append(zs(expr[genes].to_numpy(float)))
                blocks[m][2].append(zs(expr[GENES[m]].mean(1).to_numpy(float)))
        for m, (xs, gs, ts) in blocks.items():
            if not xs:
                continue
            x = np.concatenate(xs)
            g = np.vstack(gs)
            t = np.concatenate(ts)
            rho = _zrank(x[:, None])[:, 0] @ _zrank(g) / len(x)
            ok = np.isfinite(t)
            matched = float(spearmanr(x[ok], t[ok]).statistic)
            pct, rank = matched_gene_percentile(matched, rho[~np.isin(genes, GENES[m])])
            rows.append({"cohort": "pooled", "marker": m, "gene": "+".join(GENES[m]), "n": int(ok.sum()), "rho": matched,
                         "percentile": pct, "rank": rank, "n_genes": int(len(genes))})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="JSON: raw_dir, features {cohort: slide table}, output_dir, analyses")
    args = parser.parse_args(argv)
    source = Path(args.config).resolve()
    cfg = json.loads(source.read_text())
    resolve = lambda p: Path(p) if Path(p).is_absolute() else (source.parent / p).resolve()
    out = resolve(cfg.get("output_dir", "outputs/molecular"))
    out.mkdir(parents=True, exist_ok=True)
    features = {c: patient_features(pd.read_csv(resolve(p))) for c, p in cfg["features"].items()}
    analyses = cfg.get("analyses", ["prespecified", "all_genes"])
    if "reference_table" in cfg:
        reference = pd.read_csv(resolve(cfg["reference_table"]), index_col="patient")
    else:
        reference = build_reference_table(resolve(cfg["raw_dir"]))
        reference.to_csv(out / "molecular_patient_table.csv")
    result = {}
    if "prespecified" in analyses:
        table = prespecified(features, reference, n_boot=int(cfg.get("bootstrap", 1000)), seed=int(cfg.get("seed", 20261021)))
        table.to_csv(out / "prespecified_associations.csv", index=False)
        result["prespecified_tests"] = int((table["marker"] != "H&E density").sum())
    if "all_genes" in analyses:
        expression = (pd.read_csv(resolve(cfg["expression_table"]), index_col="patient") if "expression_table" in cfg
                      else read_rna(resolve(cfg["raw_dir"]) / "EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.tsv"))
        genes = all_gene_analysis(features, expression, min_median=float(cfg.get("min_median_log2", 1.0)))
        genes.to_csv(out / "matched_gene_percentile.csv", index=False)
        result["all_gene_rows"] = len(genes)
    print(json.dumps({"output_dir": str(out), **result}, indent=2))


if __name__ == "__main__":
    main()
