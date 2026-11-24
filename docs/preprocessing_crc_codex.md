# CRC-CODEX preprocessing

CRC-CODEX (Schürch et al., Mendeley Data DOI `10.17632/mpjzbtfgfr.1`, TCIA
collection CRC_FFPE-CODEX_CellNeighs, CC BY 4.0) is a co-stained TMA dataset;
one TMA core is one FOV. Its settings are in
[`configs/preprocessing/crc_codex.json`](../configs/preprocessing/crc_codex.json);
the stages are described in [preprocessing.md](preprocessing.md) and the
settings of all datasets in [preprocessing_datasets.md](preprocessing_datasets.md).

## Full dataset

Manifest `data/crc_codex/manifests/slides.csv` (template
[`templates/crc_codex_slides.csv`](../configs/preprocessing/templates/crc_codex_slides.csv)):

```text
slide_id,he_path,target_path,split
CRC_TMA_A_reg001_X01_Y01_Z11,<H&E of the core>,<92-page CODEX hyperstack of the core>,
```

`slide_id` is the core name `CRC_TMA_<A|B>_<region>`. With an empty `split`
column, the split rule (group = region number, i.e. cores A and B of the same
region) gives the case lists in
[`templates/crc_codex_case_splits.csv`](../configs/preprocessing/templates/crc_codex_case_splits.csv);
`--set split.assignments_file=templates/crc_codex_case_splits.csv --set
split.assignments_key_column=region` takes them from the table instead.

```bash
python -m heprobench preprocess --config configs/preprocessing/crc_codex.json \
  --set dataset.root_dir=/path/to/crc_codex
```

Settings: VALIS with the CODEX image as reference (`align_to_reference` true,
`crop="reference"`, Q 85); 58 channels; FOVs padded to 1536 × 2048 (48 tiles
per core); H&E tiles written by pyvips with its default JPEG settings; patch QC
on HOECHST2; Mesmer on raw DRAQ5 and Na-K-ATPase with `image_mpp=0.69`.

## Demo region from raw images

The demo bundle in `data/crc_codex_demo` contains the raw inputs of one region
and the benchmark values to compare with
([preprocessing.md, CRC-CODEX demo](preprocessing.md#crc-codex-demo-from-raw-images)):

```bash
python -m heprobench preprocess --config configs/crc_codex_demo/preprocessing.json \
  --set dataset.root_dir=data/crc_codex_demo/raw
python scripts/verify_crc_codex_demo_preprocessing.py --bundle data/crc_codex_demo
```
