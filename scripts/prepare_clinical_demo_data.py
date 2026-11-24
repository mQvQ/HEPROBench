from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


MARKERS = ["CD8A", "CD3", "CD20", "CD68", "CD163", "PD-L1", "PD-1", "FOXP3", "CD66B", "PANCK"]
GENES = {"CD8A": ["CD8A"], "CD3": ["CD3E"], "CD20": ["MS4A1"], "CD68": ["CD68"], "CD163": ["CD163"], "PD-L1": ["CD274"],
         "PD-1": ["PDCD1"], "FOXP3": ["FOXP3"], "CD66B": ["CEACAM8"], "PANCK": ["KRT8", "KRT18", "KRT19"]}
CIBERSORT_COLUMNS = ["T.cells.CD8", "T.cells.CD4.naive", "T.cells.CD4.memory.resting", "T.cells.CD4.memory.activated",
                     "T.cells.follicular.helper", "T.cells.regulatory..Tregs.", "T.cells.gamma.delta", "B.cells.naive",
                     "B.cells.memory", "Macrophages.M0", "Macrophages.M1", "Macrophages.M2", "Neutrophils"]


def write_analysis_inputs(root: Path, rng: np.random.Generator, n_patients: int = 120, cohorts: tuple[str, ...] = ("SYNA", "SYNB")) -> dict:
    """Synthetic inputs for ``heprobench clinical-analysis`` and ``heprobench molecular``.

    Per cohort: a clinical table (patient, time, event, age, stage), patient folds, a
    slide-level virtual-feature table per method, H&E slide embeddings, and four
    files in the layout of the public TCGA PanCanAtlas tables (RNA, CIBERSORT,
    ABSOLUTE purity, leukocyte fraction). Identifiers follow the TCGA barcode
    layout (12-character patient prefix, sample type 01) and are synthetic.
    """
    root.mkdir(parents=True, exist_ok=True)
    raw = root / "raw"
    raw.mkdir(exist_ok=True)
    rna_rows, cib_rows, leuk_rows, purity_rows = {}, [], [], []
    noise_genes = [f"GENE{i:03d}" for i in range(200)]
    for cohort in cohorts:
        patients = [f"{cohort}-{i // 100:02d}-{i:04d}" for i in range(n_patients)]
        immune = rng.normal(size=n_patients)
        tumor = rng.normal(size=n_patients)
        risk = 0.8 * tumor - 0.5 * immune + rng.normal(scale=0.5, size=n_patients)
        time = rng.exponential(40 * np.exp(-0.6 * risk))
        censor_time = rng.uniform(10, 120, n_patients)
        clinical = pd.DataFrame({"patient": patients, "time": np.minimum(time, censor_time) + 0.1,
                                 "event": (time <= censor_time).astype(int),
                                 "age": rng.normal(65, 10, n_patients).round(),
                                 "stage": rng.choice(["I", "II", "III", "IV"], n_patients)})
        clinical.to_csv(root / f"{cohort}_clinical.csv", index=False)
        pd.DataFrame({"patient": patients, "fold": np.arange(n_patients) % 5}).to_csv(root / f"{cohort}_folds.csv", index=False)
        he = rng.normal(size=(n_patients, 40))
        he[:, 0] += tumor
        he[:, 1] -= immune
        pd.DataFrame(he, columns=[f"f{j}" for j in range(40)]).assign(patient=patients).to_csv(root / f"{cohort}_he_embedding.csv", index=False)
        latent = {m: (tumor if m == "PANCK" else immune) + rng.normal(scale=0.8, size=n_patients) for m in MARKERS}
        for method, scale in (("method_a", 0.3), ("method_b", 1.0)):
            table = {"patient": patients, "slide": [f"{p}-01Z-00-DX1" for p in patients],
                     "n_cells_detected": rng.integers(20000, 60000, n_patients), "n_patches": 512}
            for m in MARKERS:
                for kind in ("cell__mean__", "grid__mean__"):
                    table[f"{kind}{m}"] = latent[m] + rng.normal(scale=scale, size=n_patients)
                table[f"cell__positive_fraction__{m}"] = 1 / (1 + np.exp(-table[f"cell__mean__{m}"]))
            pd.DataFrame(table).to_csv(root / f"{cohort}_{method}_slide_features.csv", index=False)
        for i, p in enumerate(patients):
            sample = f"{p}-01A-11R-A000-07"
            values = {}
            for m, genes in GENES.items():
                for g in genes:
                    values[g] = float(np.exp2(5 + latent[m][i] + rng.normal(scale=0.7)) - 1)
            for g in noise_genes:
                values[g] = float(np.exp2(rng.normal(6, 1)) - 1)
            rna_rows[sample] = values
            fractions = rng.dirichlet(np.ones(len(CIBERSORT_COLUMNS)))
            cib_rows.append({"SampleID": sample.replace("-", "."), "CancerType": cohort,
                             **dict(zip(CIBERSORT_COLUMNS, fractions * np.exp(0.3 * immune[i])))})
            leuk_rows.append((cohort, sample, float(1 / (1 + np.exp(-immune[i])))))
            purity_rows.append({"sample": sample, "call status": "called", "purity": float(1 / (1 + np.exp(-tumor[i])))})
    genes = sorted({g for v in rna_rows.values() for g in v})
    rna = pd.DataFrame({s: [v[g] for g in genes] for s, v in rna_rows.items()}, index=[f"{g}|{k}" for k, g in enumerate(genes)])
    rna.index.name = "gene_id"
    rna.to_csv(raw / "EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.tsv", sep="\t")
    pd.DataFrame(cib_rows).to_csv(raw / "TCGA.Kallisto.fullIDs.cibersort.relative.tsv", sep="\t", index=False)
    pd.DataFrame(leuk_rows).to_csv(raw / "TCGA_all_leuk_estimate.masked.20170107.tsv", sep="\t", index=False, header=False)
    pd.DataFrame(purity_rows).to_csv(raw / "TCGA_mastercalls.abs_tables_JSedit.fixed.txt", sep="\t", index=False)
    return {"root": str(root), "cohorts": list(cohorts), "patients_per_cohort": n_patients}


def main() -> None:
    parser = argparse.ArgumentParser(description="Create deidentified synthetic bags for the clinical demo")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "clinical_demo" / "data",
    )
    parser.add_argument("--patients", type=int, default=24)
    parser.add_argument("--patches", type=int, default=12)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--analysis-patients", type=int, default=120)
    args = parser.parse_args()
    if args.patients < 8:
        raise ValueError("Clinical demo needs at least eight synthetic patients")

    output_dir = args.output_dir.expanduser().resolve()
    feature_root = output_dir / "features"
    feature_root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    rows = []
    for patient_index in range(args.patients):
        patient_id = f"synthetic_patient_{patient_index:03d}"
        slide_id = f"synthetic_slide_{patient_index:03d}"
        latent_risk = float(rng.normal())
        event_time = float(np.clip(54.0 - 11.0 * latent_risk + rng.normal(scale=3.0), 4.0, 96.0))
        censor = int(patient_index % 4 == 0)
        rows.append(
            {
                "patient_id": patient_id,
                "slide_id": slide_id,
                "event_time": event_time,
                "censor": censor,
                "label": "positive" if patient_index % 2 else "negative",
            }
        )

        he = rng.normal(size=(args.patches, 8)).astype(np.float32)
        he[:, 0] += 0.35 * latent_risk
        virtual = rng.normal(scale=0.6, size=(args.patches, 4, 6)).astype(np.float32)
        virtual[:, :, 0] += latent_risk
        virtual[:, 0, 1] += 0.5 * latent_risk
        slide_dir = feature_root / slide_id
        slide_dir.mkdir(parents=True, exist_ok=True)
        np.save(slide_dir / "he_aligned.npy", he)
        np.save(slide_dir / "virtual_channels.npy", virtual)
        np.save(slide_dir / "virtual_aggregated.npy", virtual.mean(axis=1))
        (slide_dir / "patch_ids.json").write_text(
            json.dumps([f"patch_{index:03d}" for index in range(args.patches)], indent=2) + "\n",
            encoding="utf-8",
        )

    manifest = output_dir / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    analysis = write_analysis_inputs(output_dir / "analysis", rng, n_patients=args.analysis_patients)
    print(
        json.dumps(
            {
                "schema": "heprobench_synthetic_clinical_demo_v1",
                "manifest": str(manifest),
                "feature_root": str(feature_root),
                "patients": args.patients,
                "patches_per_slide": args.patches,
                "analysis_inputs": analysis,
                "contains_real_data": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
