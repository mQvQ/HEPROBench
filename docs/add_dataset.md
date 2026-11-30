# Adding a dataset

A dataset is added through its configuration files and the training-ready
format below; the framework code stays unchanged.
[`examples/new_dataset/make_toy_dataset.py`](../examples/new_dataset/make_toy_dataset.py)
writes a small dataset in this format.

## 1. Preprocessing

From one H&E image and one multiplexed image per field of view, the
[preprocessing](preprocessing.md) writes the training-ready format. Its
configuration is `configs/preprocessing/<dataset>.json` (template
`configs/preprocessing/_dataset_base.json`, example
`configs/preprocessing/crc_codex.json`) and the channel list
`configs/preprocessing/<dataset>_channels.json`.

```bash
python -m heprobench preprocess --config configs/preprocessing/<dataset>.json --dry-run
python -m heprobench preprocess --config configs/preprocessing/<dataset>.json --stage all
```

## 2. Training-ready format

```text
<dataset>/
  splits/{train,valid,test}.csv   one row per patch
  images/                         RGB H&E patches (PNG or JPEG), 256 × 256
  targets/                        uint8 arrays [H, W, channels] (.npy)
  masks/                          integer cell-ID masks [H, W] (.npy); 0 = background
  channel_names.json              channel names in target order, e.g. ["DAPI", "CD3", "PanCK"]
  channel_stats.json              training-set mean and SD per channel and of H&E RGB
  cell_annotations.csv            one row per cell
```

- Split CSV columns: `slide_name,row,col,split,image_path,target_path,mask_path`
  (paths relative to the dataset root; `row`, `col` = patch position).
- Cell IDs are unique within a slide; a cell crossing patch borders has the
  same ID in every patch.
- `cell_annotations.csv`: `slide_name,global_cell_id,split`, one column per
  marker with the measured cell-mean intensity and `<marker>_pos` with the
  binary label. The biological evaluation also needs `x,y` (centroid),
  `cell_type` and `neighborhood`.

```bash
python -m heprobench validate-data --config <experiment.json> --split train
python -m heprobench validate-data --config <experiment.json> --split test
```

## 3. Experiment configurations

Copy [`configs/crc_codex_demo/_data.json`](../configs/crc_codex_demo/_data.json)
(data paths and cell evaluation) and `configs/crc_codex_demo/<method>.json`,
and replace the paths, the channel list and the channel counts. The demo files
shorten training; remove those settings to train as in the benchmark.
`evaluation.cell.classification_markers` lists the markers that passed the
label quality control (`gmm_marker_qc.csv` of the preprocessing).
