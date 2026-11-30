# Prediction format

Predictions are written as one HDF5 file per slide, in one folder per split
(`valid/`, `test/`).

Required root attribute:

```text
schema_version = "heprobench_h5_v1"
```

Required datasets under `/data`:

```text
pred          uint8 [N, H, W, C]
rows          int32 [N]
cols          int32 [N]
grid_index    int64 [n_rows, n_cols]
channel_names string [C]
image_paths   string [N]
target_paths  string [N]
has_gt        bool [N]
```

`pred` holds the predictions on the 0–255 scale of the normalized targets,
channels in the order of the dataset's `channel_names.json`.
`heprobench.io_h5.write_slide_h5` writes this file. The CLI checks that patch
coordinates and channel names match the dataset:

```bash
python -m heprobench validate-submission --config configs/crc_codex_demo/rosie.json \
  --pred-dir outputs/crc_codex_demo/rosie/predictions/ROSIE/test --split test
```

