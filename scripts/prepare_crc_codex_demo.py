#!/usr/bin/env python3
"""Build the CRC-CODEX demo bundle from the output of the repository preprocessing.

The bundle contains whole training, validation and test regions of CRC-CODEX in
the training-ready format (H&E patches, normalized targets, cell masks, split
CSVs), the cell table of these regions with cell means, positivity labels and
the published cell types and cellular neighborhoods, a reference cell table of
all regions for the cell-type classifier, and one region as registered raw
images. Source data: Schürch et al. (2020), TCIA collection
CRC_FFPE-CODEX_CellNeighs (doi:10.7937/TCIA.2020.FQN0-0326) and Mendeley Data
doi:10.17632/mpjzbtfgfr.1, both CC BY 4.0.

Inputs (arguments):

* ``--preprocessed``: output root of ``heprobench preprocess`` with
  ``configs/preprocessing/crc_codex.json`` on all CRC-CODEX cores (patch QC
  table, tiles, masks, ``cell_table_labeled.csv``, ``gmm_marker_qc.csv``,
  ``channel_stats.json``);
* ``--matched-labels``: published labels matched to the segmented cells
  (``region, split, global_cell_id, author_type, author_cn_name``; see
  ``heprobench.biology.matching``);
* ``--quantiles-json``: the 99.9th-percentile quantiles used by the
  normalization (``{channel: {"p99.9": q, "median": m}}``);
* ``--raw-region``, ``--registered-dir``: the region whose registered H&E and
  raw CODEX channels are added under ``raw/``.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

LINEAGE = ["CD3", "CD4", "CD8", "FOXP3", "CD45RO", "CD45RA", "CD2", "CD5", "CD7", "CD20", "CD21", "CD38", "CD138",
           "CD68", "CD163", "CD11b", "CD11c", "CD15", "HLA-DR", "CD56", "CD57", "CD45", "Cytokeratin", "CDX2", "MUC-1",
           "beta-catenin", "aSMA", "Vimentin", "CD31", "CD34", "Podoplanin", "Collagen IV", "GFAP", "CD44"]
NUCLEAR = "DRAQ5"
NUCLEAR_STAINS = {"DRAQ5", "HOECHST2"}
PATCH = 256

README = """# HEPROBench CRC-CODEX demo bundle

Six CRC-CODEX TMA regions in the HEPROBench training-ready format, with the
published cell types and cellular neighborhoods of their cells, a reference
cell table of all CRC-CODEX cells, and one region as registered raw images.
The regions were processed with the HEPROBench preprocessing
(`configs/preprocessing/crc_codex.json`) from the registered H&E and raw CODEX
images of all CRC-CODEX cores.

- `splits/`, `images/`, `targets/`, `masks/`: 256 x 256 patches of 2 training,
  1 validation and 3 test regions (patches that pass the patch quality
  filters). Targets are 12 CODEX channels (`channel_names.json`) normalized as
  255 * log2(1 + min(x, q) / q) with the 99.9th percentile q of each channel
  in the training set (`normalization_quantiles.json`); masks are Mesmer
  whole-cell masks.
- `cell_annotations.csv`: cells of these regions whose centroid lies in a
  listed patch: cell means of the normalized channels, positivity labels
  (`<marker>_pos`, two-component Gaussian mixture per marker fitted on the
  cells of all regions), published cell type and neighborhood (`cell_type`,
  `neighborhood`; empty when the cell has no matched published cell).
- `reference_cells.csv.gz`: all cells of the 139 CRC-CODEX regions with the
  cell means of 34 lineage markers and the published labels, for the cell-type
  classifier.
- `raw/`: one test region as registered H&E (`he_registered.ome.tiff`) and 8 raw
  CODEX channels (`codex_raw_subset.tif`), with the quantiles and patch QC
  values of that region for verification.
- `channel_stats.json` (training-set mean and SD of each normalized channel and
  of the H&E RGB values), `normalization_quantiles.json`,
  `gating_valid_markers.json`, `provenance.json`, `SHA256SUMS`.

Built with `scripts/prepare_crc_codex_demo.py` of the HEPROBench repository.

## Source and license

Derived from Schürch, C. M. et al. Coordinated cellular neighborhoods
orchestrate antitumoral immunity at the colorectal cancer invasive front.
Cell 182, 1341–1359 (2020):

- images: The Cancer Imaging Archive, collection CRC_FFPE-CODEX_CellNeighs,
  doi:10.7937/TCIA.2020.FQN0-0326, CC BY 4.0;
- cell types and neighborhoods: Mendeley Data, doi:10.17632/mpjzbtfgfr.1,
  CC BY 4.0.

This bundle is distributed under CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/). Changes: registration of H&E to
CODEX, tiling, intensity normalization, cell segmentation, positivity labels
and transfer of the published labels to the segmented cells (HEPROBench
preprocessing).
"""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cells(table: pd.DataFrame) -> pd.DataFrame:
    """Cell rows with the bundle's identifier and coordinate columns.

    ``x`` and ``y`` are the centroid row and column in FOV pixels, the coordinate order of the cell
    tables to which the published labels were matched.
    """
    out = table.rename(columns={"centroid_y": "x", "centroid_x": "y"})
    out.insert(0, "tma", out.slide_name.str.split("_").str[2])
    return out


def _write_raw_region(args, out: Path, qc: pd.DataFrame, channels_all: list[str]) -> None:
    """Registered H&E and a raw CODEX channel subset of one region, plus its quantiles and patch QC values."""
    import tifffile

    region = args.raw_region
    short = "_".join(region.split("_")[3:])  # regNNN_X01_Y01_Zzz
    raw_dir = out / "raw" / region
    raw_dir.mkdir(parents=True)
    retained = json.loads(args.retained_indices.read_text())["tiling"]["retained_channel_indices"]
    names = args.raw_channels.split(",")
    pages = [retained[channels_all.index(n)] for n in names]
    with tifffile.TiffFile(args.registered_dir / f"{short}.tif") as tif:
        stack = np.stack([tif.pages[i].asarray() for i in pages], axis=0)
    tifffile.imwrite(raw_dir / "codex_raw_subset.tif", stack, compression="zlib", photometric="minisblack")
    shutil.copyfile(args.registered_dir / f"{short}_he.ome.tiff", raw_dir / "he_registered.ome.tiff")
    (out / "raw" / "channels.json").write_text(json.dumps(
        [{"name": n, "page_in_subset": k, "page_in_hyperstack": int(i)} for k, (n, i) in enumerate(zip(names, pages))], indent=1))
    q = json.loads(args.quantiles_json.read_text())
    reference = {"region": region, "quantiles_99.9": {n: q[n]["p99.9"] if isinstance(q[n], dict) else q[n] for n in names}}
    rows = qc[qc.fov_name == region].sort_values(["fov_row", "fov_col"])
    rows[["fov_row", "fov_col", "nuclear_std", "robust_nmi", "nmi", "qc_pass"]].to_csv(
        out / "raw" / "reference_patch_qc.csv", index=False)
    (out / "raw" / "reference.json").write_text(json.dumps(reference, indent=1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preprocessed", type=Path, required=True, help="Output root of heprobench preprocess (all cores)")
    p.add_argument("--matched-labels", type=Path, required=True)
    p.add_argument("--quantiles-json", type=Path, required=True, help="99.9th-percentile normalization quantiles")
    p.add_argument("--target-markers", default="CD3,CD4,CD8,CD20,CD38,CD68,CD15,CD45,Cytokeratin,aSMA,CD31",
                   help="Markers of the demo target arrays (besides the nuclear channel)")
    p.add_argument("--regions", type=Path, required=True, help="JSON {split: [region, ...]} of regions with images")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--raw-region", default=None, help="Region whose registered raw pair is added under raw/")
    p.add_argument("--registered-dir", type=Path, default=None,
                   help="Directory with <reg>.tif (CODEX hyperstack) and <reg>_he.ome.tiff of the raw region")
    p.add_argument("--raw-channels", default="HOECHST2,DRAQ5,Na-K-ATPase,CD3,CD20,CD45,CD68,Cytokeratin",
                   help="Channels of the raw subset (names of the target panel)")
    p.add_argument("--retained-indices", type=Path, default=None,
                   help="Preprocessing config with tiling.retained_channel_indices (raw page of each target channel)")
    args = p.parse_args()

    root, out = args.preprocessed, args.output
    if out.exists():
        raise SystemExit(f"{out} exists")
    channels_all = json.loads((root / "channel_names.json").read_text())
    channels = [NUCLEAR] + [m for m in args.target_markers.split(",") if m in channels_all]
    index = [channels_all.index(m) for m in channels]
    regions = json.loads(args.regions.read_text())
    matched = pd.read_csv(args.matched_labels, dtype={"global_cell_id": str})
    qc = pd.read_csv(root / "manifests" / "patch_qc.csv")
    masks = pd.read_csv(root / "manifests" / "patches_with_masks.csv").set_index(["fov_name", "fov_row", "fov_col"]).mask_path
    cells = pd.read_csv(root / "cell_table_labeled.csv", dtype={"global_cell_id": str})
    for sub in ("images", "targets", "masks", "splits"):
        (out / sub).mkdir(parents=True)

    # Patches of the selected regions that pass the patch QC.
    patch_rows, cell_rows = {s: [] for s in regions}, []
    for split, names in regions.items():
        for region in names:
            rows = qc[(qc.fov_name == region) & (qc.qc_pass == 1)].sort_values(["fov_row", "fov_col"])
            if rows.empty or set(rows.split) != {split}:
                raise SystemExit(f"{region} has no passing patches in the {split} split")
            for r in rows.itertuples():
                name = f"{region}_patch_{r.fov_row:03d}_{r.fov_col:03d}"
                shutil.copyfile(root / r.image_path, out / "images" / f"{name}.jpg")
                target = np.load(root / r.target_path)[..., index]
                np.save(out / "targets" / f"{name}.npy", np.ascontiguousarray(target.astype(np.uint8)))
                mask = np.load(root / masks.loc[(region, r.fov_row, r.fov_col)]).astype(np.int32)
                np.save(out / "masks" / f"{name}.npy", mask)
                patch_rows[split].append({"slide_name": region, "row": r.row, "col": r.col, "split": split,
                                          "image_path": f"images/{name}.jpg", "target_path": f"targets/{name}.npy",
                                          "mask_path": f"masks/{name}.npy"})
            # cells of the region whose centroid lies in one of its passing patches
            region_cells = _cells(cells[(cells.fov_name == region) & (cells.is_eval_cell == 1)].copy())
            labels = matched[matched.region == region].set_index("global_cell_id")
            region_cells["cell_type"] = region_cells.global_cell_id.map(labels.author_type)
            region_cells["neighborhood"] = region_cells.global_cell_id.map(labels.author_cn_name)
            cell_rows.append(region_cells[["slide_name", "split", "tma", "global_cell_id", "x", "y", *channels,
                                           *[f"{m}_pos" for m in channels], "cell_type", "neighborhood"]])

    fields = ["slide_name", "row", "col", "split", "image_path", "target_path", "mask_path"]
    for split, rows in patch_rows.items():
        with open(out / "splits" / f"{split}.csv", "w", newline="") as handle:
            w = csv.DictWriter(handle, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    pd.concat(cell_rows).to_csv(out / "cell_annotations.csv", index=False, float_format="%.5g")
    (out / "channel_names.json").write_text(json.dumps(channels, indent=1))
    q = json.loads(args.quantiles_json.read_text())
    (out / "normalization_quantiles.json").write_text(json.dumps({m: q[m] for m in channels}, indent=1))
    stats = json.loads((root / "channel_stats.json").read_text())
    subset = {m: {"mean": stats[m]["mean"], "std": stats[m]["std"], "channel_idx": i} for i, m in enumerate(channels)}
    subset["RGB"] = stats["RGB"]
    (out / "channel_stats.json").write_text(json.dumps(subset, indent=1))
    gate_qc = pd.read_csv(root / "gmm_marker_qc.csv")
    valid = set(gate_qc.loc[gate_qc.gating_valid == 1, "marker"])
    (out / "gating_valid_markers.json").write_text(json.dumps(
        [m for m in channels if m in valid and m not in NUCLEAR_STAINS], indent=1))

    # Reference cell table of all regions (classifier training, ranks, neighborhoods).
    reference = []
    for region, m in matched.groupby("region"):
        region_cells = _cells(cells[cells.fov_name == region].copy())
        region_cells = region_cells[np.isfinite(region_cells[channels_all].to_numpy(float)).all(1)]
        lab = m.set_index("global_cell_id")
        order = pd.Index(m.global_cell_id).get_indexer(region_cells.global_cell_id)
        region_cells = region_cells.assign(_o=np.where(order >= 0, order, len(m) + np.arange(len(region_cells)))).sort_values("_o")
        region_cells["cell_type"] = region_cells.global_cell_id.map(lab.author_type)
        region_cells["neighborhood"] = region_cells.global_cell_id.map(lab.author_cn_name)
        region_cells["split"] = m.split.iloc[0]
        reference.append(region_cells[["slide_name", "split", "tma", "global_cell_id", "x", "y", *LINEAGE,
                                       "cell_type", "neighborhood"]])
    pd.concat(reference).to_csv(out / "reference_cells.csv.gz", index=False, float_format="%.5g")

    if args.raw_region:
        _write_raw_region(args, out, qc, channels_all)

    (out / "provenance.json").write_text(json.dumps({
        "dataset": "CRC-CODEX (Schürch et al., Cell 2020)",
        "sources": {"images": "TCIA CRC_FFPE-CODEX_CellNeighs, doi:10.7937/TCIA.2020.FQN0-0326, CC BY 4.0",
                    "cell types and neighborhoods": "CRC_clusters_neighborhoods_markers.csv, Mendeley Data doi:10.17632/mpjzbtfgfr.1, CC BY 4.0"},
        "regions": regions, "channels": channels, "patch_size": PATCH,
        "processing": "HEPROBench preprocessing (configs/preprocessing/crc_codex.json): registration, normalization 255 * log2(1 + min(x, q) / q) with the 99.9th training percentile q, 256-px patches with nuclear-std and NMI filters, Mesmer whole-cell masks, GMM positivity labels fitted on all cores; published labels transferred by mutual nearest neighbors within 4 µm",
    }, indent=1))
    (out / "README.md").write_text(README)
    files = sorted(p for p in out.rglob("*") if p.is_file())
    (out / "SHA256SUMS").write_text("".join(f"{_sha256(f)}  {f.relative_to(out)}\n" for f in files))
    print(json.dumps({"output": str(out), "regions": regions, "channels": len(channels), "files": len(files)}, indent=1))


if __name__ == "__main__":
    main()
