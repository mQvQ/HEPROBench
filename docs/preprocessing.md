# Preprocessing

`python -m heprobench preprocess` turns paired H&E and multiplexed images into
the [training-ready format](add_dataset.md#2-training-ready-format). The code
is in [`heprobench/preprocessing/`](../heprobench/preprocessing), the settings
of each dataset in [`configs/preprocessing/`](../configs/preprocessing)
(`<dataset>.json` and `<dataset>_channels.json`) for the nine benchmark
datasets: `crc_codex`, `aml_codex`, `mt_codex`, `hemit`, `nsclc_imc`,
`spatch_codex`, `crc_mihc_p1`, `crc_mihc_p2` and `stad_mihc`. The datasets
are not included in the repository.

```bash
pip install -r requirements-preprocessing.txt
python -m heprobench preprocess --config configs/preprocessing/crc_codex.json \
  --set dataset.root_dir=<path to the dataset> --dry-run
python -m heprobench preprocess --config configs/preprocessing/crc_codex.json \
  --set dataset.root_dir=<path to the dataset> --stage all
```

VALIS (registration), DeepCell (Mesmer segmentation), OpenSlide and StarDist
are listed in `requirements-preprocessing.txt` as comments and are installed
separately; a separate environment may be needed for each.

## Input

`<dataset.root_dir>/manifests/slides.csv` lists one image pair per row
(templates in [`configs/preprocessing/templates/`](../configs/preprocessing/templates)):
sample, slide and field-of-view identifiers, `he_path` and `target_path`
(relative to `dataset.root_dir`) and, optionally, `split`.

## Stages

`--stage` selects stages (default `all`, in this order); each writes
`reports/<stage>.json`.

| Stage | Output |
| --- | --- |
| `split` | train/valid/test assignment by group |
| `register` | H&E registered to the multiplexed image (VALIS) or taken as registered |
| `registration-qc` | optional overlays for visual inspection (`registration_qc.enabled`) |
| `tile` | 256 × 256 tiles |
| `normalize` | per channel `uint8(255 · log2(1 + min(x, q) / q))`, `q` = 99.9th percentile of the training tiles |
| `patch-qc` | patch filter on the nuclear channel and H&E; `splits/{train,valid,test}.csv`, `channel_stats.json` |
| `segment` | cell masks (Mesmer, or masks from a directory) |
| `cell-extract` | `cell_table.csv` with cell-mean intensities |
| `gate` | binary labels from a two-component Gaussian mixture per marker; `cell_annotations.csv`, `gmm_marker_qc.csv` |

Set `data.root_dir` of an experiment configuration to the output root,
`data.csv_path` to `splits/{split}.csv` and `data.channel_names_file` to
`channel_names.json`.

## CRC-CODEX demo region

The demo bundle contains one region as registered raw images:

```bash
python -m heprobench preprocess --config configs/crc_codex_demo/preprocessing.json \
  --set dataset.root_dir=data/crc_codex_demo/raw
python scripts/verify_crc_codex_demo_preprocessing.py --bundle data/crc_codex_demo \
  --output outputs/crc_codex_demo/preprocessing
```

The verification script prints the differences from the values stored in the
bundle. With JPEG encoders other than libvips 8.10.6 and libjpeg 9e, the H&E
tiles differ by a few grey levels.
