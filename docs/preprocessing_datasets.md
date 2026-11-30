# Dataset settings

One JSON per dataset in [`configs/preprocessing/`](../configs/preprocessing)
(inheriting [`_dataset_base.json`](../configs/preprocessing/_dataset_base.json))
sets the panel and every stage; the stages themselves are described in
[preprocessing.md](preprocessing.md).

```bash
python -m heprobench preprocess --config configs/preprocessing/<dataset>.json \
  --set dataset.root_dir=/path/to/<dataset> --dry-run
```

| Dataset | JSON | Scenario | FOV | Channels | Access |
| --- | --- | --- | --- | ---: | --- |
| CRC-CODEX | `crc_codex.json` | co-stained | TMA core | 58 | public |
| AML-CODEX | `aml_codex.json` | co-stained | listed 2048 × 2048 region | 54 | public |
| MT-CODEX | `mt_codex.json` | co-stained | TMA core | 60 | public |
| HEMIT | `hemit.json` | co-stained | supplied region | 3 | public |
| NSCLC-IMC | `nsclc_imc.json` | adjacent | TMA core | 28 | on request to the original authors |
| CRC-mIHC-P1 | `crc_mihc_p1.json` | co-stained | supplied 2048 × 2048 region | 7 | in-house, not public |
| CRC-mIHC-P2 | `crc_mihc_p2.json` | co-stained | supplied 2048 × 2048 region | 7 | in-house, not public |
| STAD-mIHC | `stad_mihc.json` | co-stained | TMA core | 11 | in-house, not public |
| SPATCH-CODEX | `spatch_codex.json` | adjacent | listed 2048 × 2048 region | 17 | public |

None of the datasets is included in the repository; their sources are given in
the Data Availability section of the article.

Common to all datasets: 256 × 256 tiles; `q` = 99.9th percentile (TDigest)
of training tiles; log2 normalization to 0–255
([preprocessing](preprocessing.md#stages)); patch filter `nuclear_std > 11` and `robust_nmi > 0.03`; Mesmer
on min-max scaled raw intensities with `maxima_algorithm = peak_local_max`;
GMM labels fitted on all cells (per-FOV quota, cap 500,000, seed 42).

## Registration, tiling and normalization

| Dataset | Registration | Edge tiles | H&E tile writer | `q` sample |
| --- | --- | --- | --- | --- |
| CRC-CODEX | VALIS, CODEX reference, `align_to_reference` true, Q 85 | padded | pyvips default (Q 75) | 10,000 px per training tile |
| AML-CODEX | VALIS, mIHC reference, `align_to_reference` VALIS default, Q 85 | padded | region PIL JPEG Q 100, tiles cv2 Q 95 | 10,000 px per training tile |
| MT-CODEX | VALIS, CODEX reference, `align_to_reference` true, Q 85 | padded | pyvips default (Q 75) | 10,000 px per training tile |
| HEMIT | pre-registered | padded | PIL Q 95 | identity transform (8-bit inputs) |
| NSCLC-IMC | pre-registered | padded | pyvips default (Q 75) | 10,000 px per training tile |
| CRC-mIHC-P1/P2 | pre-registered | complete tiles only | cv2 Q 95 | 10,000 px per training tile |
| STAD-mIHC | VALIS, panel-1 image reference, H&E and panel 2 moving; H&E resampled 0.2723 → 0.345 µm/px (INTER_AREA) | padded | uncompressed TIFF | 1,000 px per tile, random 25% of training tiles (seed 42) |
| SPATCH-CODEX | VALIS, H&E reference, CODEX moving; H&E resampled to the CODEX pixel size (INTER_AREA, JPEG Q 90) | padded | region PIL JPEG Q 100, tiles cv2 Q 95 | 10,000 px per training region (unpadded) |

Raw channel selection:

- CRC-CODEX: 92-page hyperstack, 58 channels (HOECHST2 at raw index 4, DRAQ5 at
  91; other Hoechst cycles, blank and empty channels left out).
- MT-CODEX: 88 raw channels, 60 retained (HOECHST2 at raw index 4, DRAQ5 at 87).
- NSCLC-IMC: raw stack indices 5–32.
- HEMIT: source order `[PanCK, CD3, DAPI]`, kept.
- STAD-mIHC: panel 1 `[DAPI, CD8A, PD-L1, CD66B, CD163, CD68]` and panel 2
  `[DAPI, CD3, PD-1, FOXP3, CD20, PANCK]` concatenated, panel-2 DAPI left out.

## Patch QC and segmentation

| Dataset | Patch-QC nuclear channel | `nuclear_std` computed on | Mesmer nuclear | Mesmer boundary | `image_mpp` |
| --- | --- | --- | --- | --- | --- |
| CRC-CODEX | HOECHST2 | HOECHST2 | DRAQ5 | Na-K-ATPase | 0.69 |
| AML-CODEX | DAPI | DAPI | DAPI | NAKATPASE | 0.69 |
| MT-CODEX | HOECHST2 | HOECHST1 (raw index 0) with q = 1974.55 (99th percentile) | DRAQ5 | Na-K-ATPase | 0.69 |
| HEMIT | PanCK | PanCK | DAPI | max(PanCK, CD3) | not passed |
| NSCLC-IMC | DNA1 | DNA1 with q = 34.61 (99th percentile) | DNA1 | max(aSMA, Vimentin, Pancytokeratin, CD45) | 0.25 |
| CRC-mIHC-P1/P2 | DAPI | DAPI | supplied region masks (`fov_masks`) | – | – |
| STAD-mIHC | DAPI | DAPI | DAPI | max(PANCK, CD3, CD68, CD20) | not passed |
| SPATCH-CODEX | DAPI | DAPI | DAPI | HLA-A | not passed |

`robust_nmi` always uses the patch-QC nuclear channel after the 99.9th-percentile
normalization. Where the boundary is a maximum, each channel is min-max scaled
over the FOV first.

## Splits and supplied inputs

| Dataset | Split | Inputs supplied with the manifest |
| --- | --- | --- |
| CRC-CODEX | seeded rule, group = region number (`(reg\d{3})`, sorted); reproduces `templates/crc_codex_case_splits.csv` | – |
| AML-CODEX | seeded rule, group = slide (`group_id`, order of the manifest) | region corners (`region_y_px`, `region_x_px`) of the tissue regions |
| MT-CODEX | seeded rule, group = core (order of the manifest) | – |
| NSCLC-IMC | seeded rule, group = core (order of the manifest) | registered pairs |
| HEMIT | `split` column | registered regions |
| CRC-mIHC-P1/P2 | `split` column (by slide) | registered regions and region masks (`mask_path`) |
| STAD-mIHC | `split` column (by patient) | panel-2 image (`target_p2_path`) |
| SPATCH-CODEX | `split` column (by slide) | region corners; H&E and CODEX pixel sizes (`he_mpp`, `multiplex_mpp`) |

The seeded rule shuffles the unique groups in the given order, so the manifest
row order determines the result; with a complete `split` column the
assignment is kept as supplied.
