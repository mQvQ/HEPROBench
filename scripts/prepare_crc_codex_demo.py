#!/usr/bin/env python3
"""Build the CRC-CODEX demo bundle from the preprocessed benchmark data.

The bundle contains whole test, validation and training regions of CRC-CODEX in
the training-ready format (H&E patches, normalized targets, cell masks, split
CSVs), the cell table of these regions with measured intensities, positivity
labels and the published cell types and cellular neighborhoods, and a
reference cell table of all regions for the cell-type classifier. Source data:
Schürch et al. (2020), TCIA collection CRC_FFPE-CODEX_CellNeighs
(doi:10.7937/TCIA.2020.FQN0-0326) and Mendeley Data doi:10.17632/mpjzbtfgfr.1,
both CC BY 4.0.

Inputs (arguments): the preprocessed CRC-CODEX root (split CSVs, ``he/``,
``if_image/``, the Mesmer mask directory and ``fov-stage0-h5ad/``), the channel
list of the targets, and the table of published labels matched to the
benchmark cells (``region, split, global_cell_id, author_type,
author_cn_name``; see ``heprobench.biology.matching``).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

LINEAGE = ["CD3", "CD4", "CD8", "FOXP3", "CD45RO", "CD45RA", "CD2", "CD5", "CD7", "CD20", "CD21", "CD38", "CD138",
           "CD68", "CD163", "CD11b", "CD11c", "CD15", "HLA-DR", "CD56", "CD57", "CD45", "Cytokeratin", "CDX2", "MUC-1",
           "beta-catenin", "aSMA", "Vimentin", "CD31", "CD34", "Podoplanin", "Collagen IV", "GFAP", "CD44"]
NUCLEAR = "DRAQ5"
PATCH = 256


def _value(z):
    if isinstance(z, h5py.Group):
        return np.asarray(_value(z["categories"]))[z["codes"][:]]
    return z.asstr()[()] if h5py.check_string_dtype(z.dtype) else z[()]


def _read_cells(path: Path) -> tuple[pd.DataFrame, list[str]]:
    with h5py.File(path, "r") as h:
        obs = h["obs"]
        key = obs.attrs.get("_index", "_index")
        ids = np.asarray(_value(obs[key])).astype(str)
        if (ids == "").all() and "global_cell_id" in obs:
            ids = np.asarray(_value(obs["global_cell_id"])).astype(str)
        var = list(np.asarray(_value(h["var"][h["var"].attrs.get("_index", "_index")])).astype(str))
        x = np.asarray(h["X"][:], float)
        xy = np.asarray(h["obsm/spatial"][:], float)
        labels = {c: np.asarray(_value(obs[c])) for c in obs.keys() if str(c).endswith("_pos")}
    frame = pd.DataFrame(x, columns=var)
    frame.insert(0, "y", xy[:, 1])
    frame.insert(0, "x", xy[:, 0])
    frame.insert(0, "global_cell_id", ids)
    for c, v in labels.items():
        frame[c] = v.astype(int)
    return frame, var


def _mask_path(root: Path, target_rel: str, mask_dir: str) -> Path:
    rel = target_rel.replace("if_image_newest/", f"{mask_dir}/").replace("if_image/", f"{mask_dir}/")
    return root / rel.replace("_codex_patch", "_mask_patch")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_raw_region(args, out: Path, channels_all: list[str]) -> None:
    """Registered H&E and a raw (unnormalized) CODEX channel subset of one region, plus reference values."""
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
    q = json.loads(args.quantiles_json.read_text()) if args.quantiles_json else {}
    reference = {"region": region, "quantiles_99.9": {n: q.get(n, {}).get("p99.9", q.get(n)) if isinstance(q.get(n), dict) else q.get(n) for n in names}}
    if args.qc_table:
        qc = pd.read_csv(args.qc_table)
        rows = qc[qc.image_path.str.contains(f"/{region}/", regex=False)]
        rows[["image_path", "DAPI_std", "robust_nmi_value", "nmi_value"]].to_csv(out / "raw" / "reference_patch_qc.csv", index=False)
    (out / "raw" / "reference.json").write_text(json.dumps(reference, indent=1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--channels-json", type=Path, required=True, help="Channel names of the target arrays, in order")
    p.add_argument("--matched-labels", type=Path, required=True)
    p.add_argument("--quantiles-json", type=Path, default=None, help="99.9th-percentile normalization quantiles")
    p.add_argument("--channel-stats", type=Path, default=None,
                   help="Training-set mean/SD of each normalized channel and of the H&E RGB values (method input statistics)")
    p.add_argument("--gating-valid", type=Path, default=None, help="JSON list of gating-valid markers")
    p.add_argument("--mask-dir", default="slide-seg-deepcell-mask-mesmer")
    p.add_argument("--target-markers", default="CD3,CD4,CD8,CD20,CD38,CD68,CD15,CD45,Cytokeratin,aSMA,CD31",
                   help="Markers of the demo target arrays (besides the nuclear channel)")
    p.add_argument("--csv-pattern", default="{split}_filter_dapi_std_11_inv_red_nmi_003_patch_meta.csv")
    p.add_argument("--regions", type=Path, required=True, help="JSON {split: [region, ...]} of regions with images")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--raw-region", default=None, help="Region whose registered raw pair is added under raw/")
    p.add_argument("--registered-dir", type=Path, default=None,
                   help="Directory with <reg>.tif (CODEX hyperstack) and <reg>_he.ome.tiff of the raw region")
    p.add_argument("--raw-channels", default="HOECHST2,DRAQ5,Na-K-ATPase,CD3,CD20,CD45,CD68,Cytokeratin",
                   help="Channels of the raw subset (names of the target panel)")
    p.add_argument("--retained-indices", type=Path, default=None,
                   help="Preprocessing config with tiling.retained_channel_indices (raw page of each target channel)")
    p.add_argument("--qc-table", type=Path, default=None, help="Patch QC table of the cohort (for the reference values)")
    args = p.parse_args()

    root, out = args.data_root, args.output
    if out.exists():
        raise SystemExit(f"{out} exists")
    channels_all = json.loads(args.channels_json.read_text())
    channels = [NUCLEAR] + [m for m in args.target_markers.split(",") if m in channels_all]
    index = [channels_all.index(m) for m in channels]
    regions = json.loads(args.regions.read_text())
    matched = pd.read_csv(args.matched_labels, dtype={"global_cell_id": str})
    for sub in ("images", "targets", "masks", "splits"):
        (out / sub).mkdir(parents=True)

    # Patches of the selected regions (only patches that passed the benchmark quality filters).
    patch_rows, cell_rows = {s: [] for s in regions}, []
    for split, names in regions.items():
        table = pd.read_csv(root / args.csv_pattern.format(split=split))
        for region in names:
            rows = table[table.slide_name == region]
            if rows.empty:
                raise SystemExit(f"{region} has no patches in the {split} split")
            centroids: dict[int, list[float]] = {}
            patches = set()
            for r in rows.itertuples():
                stem = Path(r.image_path).stem
                rr, cc = (int(v) for v in stem.rsplit("_", 2)[-2:])
                patches.add((rr, cc))
                name = f"{region}_patch_{rr:03d}_{cc:03d}"
                shutil.copyfile(root / r.image_path, out / "images" / f"{name}.jpg")
                target = np.load(root / r.target_path)[..., index]
                np.save(out / "targets" / f"{name}.npy", np.ascontiguousarray(target.astype(np.uint8)))
                mask = np.load(_mask_path(root, r.target_path, args.mask_dir)).astype(np.int32)
                np.save(out / "masks" / f"{name}.npy", mask)
                yy, xx = np.nonzero(mask)
                ids, inv = np.unique(mask[yy, xx], return_inverse=True)
                sy = np.bincount(inv, weights=yy + rr * PATCH)
                sx = np.bincount(inv, weights=xx + cc * PATCH)
                n = np.bincount(inv)
                for k, cid in enumerate(ids.tolist()):
                    acc = centroids.setdefault(int(cid), [0.0, 0.0, 0.0])
                    acc[0] += sy[k]; acc[1] += sx[k]; acc[2] += n[k]
                patch_rows[split].append({"slide_name": region, "row": rr, "col": cc, "split": split,
                                          "image_path": f"images/{name}.jpg", "target_path": f"targets/{name}.npy",
                                          "mask_path": f"masks/{name}.npy"})
            # cells of the region whose centroid lies in one of its quality-filtered patches
            keep = {cid for cid, (sy_, sx_, n_) in centroids.items() if (int(sy_ / n_ // PATCH), int(sx_ / n_ // PATCH)) in patches}
            cells, var = _read_cells(root / "fov-stage0-h5ad" / region / "stage0_fov_gmm.h5ad")
            cells = cells[cells.global_cell_id.astype(int).isin(keep)].copy()
            labels = matched[matched.region == region].set_index("global_cell_id")
            cells["cell_type"] = cells.global_cell_id.map(labels.author_type)
            cells["neighborhood"] = cells.global_cell_id.map(labels.author_cn_name)
            cells.insert(0, "tma", region.split("_")[2])
            cells.insert(0, "split", split)
            cells.insert(0, "slide_name", region)
            cell_rows.append(cells[["slide_name", "split", "tma", "global_cell_id", "x", "y", *channels,
                                    *[f"{m}_pos" for m in channels if f"{m}_pos" in cells], "cell_type", "neighborhood"]])

    fields = ["slide_name", "row", "col", "split", "image_path", "target_path", "mask_path"]
    for split, rows in patch_rows.items():
        with open(out / "splits" / f"{split}.csv", "w", newline="") as handle:
            w = csv.DictWriter(handle, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    pd.concat(cell_rows).to_csv(out / "cell_annotations.csv", index=False, float_format="%.5g")
    (out / "channel_names.json").write_text(json.dumps(channels, indent=1))
    if args.quantiles_json:
        q = json.loads(args.quantiles_json.read_text())
        (out / "normalization_quantiles.json").write_text(json.dumps({m: q[m] for m in channels}, indent=1))
    if args.channel_stats:
        stats = json.loads(args.channel_stats.read_text())
        subset = {m: {**stats[m], "channel_idx": i} for i, m in enumerate(channels)}
        subset["RGB"] = stats["RGB"]
        (out / "channel_stats.json").write_text(json.dumps(subset, indent=1))
    if args.gating_valid:
        valid = [m for m in json.loads(args.gating_valid.read_text()) if m in channels]
        (out / "gating_valid_markers.json").write_text(json.dumps(valid, indent=1))

    # Reference cell table of all regions (classifier training, ranks, neighborhoods).
    reference = []
    for region, m in matched.groupby("region"):
        cells, _ = _read_cells(root / "fov-stage0-h5ad" / region / "stage0_fov_gmm.h5ad")
        cells = cells[np.isfinite(cells[channels_all].to_numpy(float)).all(1)].copy()
        lab = m.set_index("global_cell_id")
        order = pd.Index(m.global_cell_id).get_indexer(cells.global_cell_id)
        cells = cells.assign(_o=np.where(order >= 0, order, len(m) + np.arange(len(cells)))).sort_values("_o")
        cells["cell_type"] = cells.global_cell_id.map(lab.author_type)
        cells["neighborhood"] = cells.global_cell_id.map(lab.author_cn_name)
        cells.insert(0, "tma", region.split("_")[2])
        cells.insert(0, "split", m.split.iloc[0])
        cells.insert(0, "slide_name", region)
        reference.append(cells[["slide_name", "split", "tma", "global_cell_id", "x", "y", *LINEAGE, "cell_type", "neighborhood"]])
    pd.concat(reference).to_csv(out / "reference_cells.csv.gz", index=False, float_format="%.5g")

    if args.raw_region:
        _write_raw_region(args, out, channels_all)

    (out / "provenance.json").write_text(json.dumps({
        "dataset": "CRC-CODEX (Schürch et al., Cell 2020)",
        "sources": {"images": "TCIA CRC_FFPE-CODEX_CellNeighs, doi:10.7937/TCIA.2020.FQN0-0326, CC BY 4.0",
                    "cell types and neighborhoods": "CRC_clusters_neighborhoods_markers.csv, Mendeley Data doi:10.17632/mpjzbtfgfr.1, CC BY 4.0"},
        "regions": regions, "channels": channels, "patch_size": PATCH,
        "processing": "HEPROBench preprocessing: registration, 99.9th-percentile log normalization, 256-px patches with nuclear-std and NMI filters, Mesmer whole-cell masks, GMM positivity labels; published labels transferred by mutual nearest neighbors within 4 µm",
    }, indent=1))
    files = sorted(p for p in out.rglob("*") if p.is_file())
    (out / "SHA256SUMS").write_text("".join(f"{_sha256(f)}  {f.relative_to(out)}\n" for f in files))
    print(json.dumps({"output": str(out), "regions": regions, "channels": len(channels), "files": len(files)}, indent=1))


if __name__ == "__main__":
    main()
