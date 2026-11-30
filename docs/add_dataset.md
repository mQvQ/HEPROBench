# Adding a dataset

A dataset is added through two configuration files and the training-ready
data format; the framework code stays unchanged. The template
[`examples/new_dataset/make_toy_dataset.py`](../examples/new_dataset/make_toy_dataset.py)
writes a small dataset in this format, and
[`tests/test_extending.py`](../tests/test_extending.py) trains, evaluates and
validates a method on it.

## 1. From raw images to the training-ready format

Raw inputs are one H&E image and one multiplexed image (channels last) per
field of view (TMA core or region), and a slide manifest. The preprocessing
pipeline ([Preprocessing](preprocessing.md)) registers H&E to the multiplexed
image (an optional overlay step, `registration_qc.enabled`, supports visual
inspection), normalizes the channels, tiles the fields of view, applies the patch
quality filters, segments cells, measures cell intensities and fits the
positivity labels. Its configuration has two parts:

- `configs/preprocessing/<dataset>.json`: dataset description, split, and the
  settings of every stage (template: `_dataset_base.json`, complete example:
  `crc_codex.json`);
- `configs/preprocessing/<dataset>_channels.json`: the channel names in target
  order. The raw channel index of each target channel
  (`tiling.retained_channel_indices`), the nuclear channel for patch QC and the
  segmentation channels are settings of the dataset JSON.

```bash
python -m heprobench preprocess --config configs/preprocessing/<dataset>.json --dry-run
python -m heprobench preprocess --config configs/preprocessing/<dataset>.json --stage split --stage register
python -m heprobench preprocess --config configs/preprocessing/<dataset>.json --stage all
```

## 2. Training-ready format

```text
<dataset>/
  splits/{train,valid,test}.csv   one row per patch
  images/                         RGB H&E patches (PNG or JPEG), square
  targets/                        uint8 arrays [H, W, channels] (.npy)
  masks/                          integer cell-ID masks [H, W] (.npy); 0 = background
  channel_names.json              channel names in target order
  channel_stats.json              training-set mean and SD per channel and of H&E RGB (written by preprocessing)
  cell_annotations.csv            one row per cell
```

Patch CSV columns: `slide_name,row,col,split,image_path,target_path,mask_path`
(paths relative to the dataset root; `row`, `col` = patch position in the field
of view). Cell IDs are unique within a slide; a cell crossing patch borders has
the same ID in every patch. `cell_annotations.csv` has
`slide_name,global_cell_id,split`, one column per marker with the measured
cell-mean intensity and `<marker>_pos` with the binary label; for the
biological evaluation also `x,y` (centroid), a grouping column for the
percentile ranks (e.g. `tma`), `cell_type` and `neighborhood` where annotations
exist. See [Data format](data_format.md).

```bash
python -m heprobench validate-data --config <experiment.json> --split train
python -m heprobench validate-data --config <experiment.json> --split test
```

## 3. Experiment configurations

The CRC-CODEX demo configurations are examples for all ten method
configurations:
[`configs/crc_codex_demo/_data.json`](../configs/crc_codex_demo/_data.json)
sets the data paths that the methods read and the cell evaluation, and
`configs/crc_codex_demo/<method>.json` adds what each method needs besides
the benchmark settings it extends: the channel count where the method's own
code takes it as an argument (`input_nc`/`output_nc` and similar), and the
checkpoint that `train` writes, which `infer` reads. For a new dataset, copy
both files and replace the paths, the channel list and the channel counts.
The demo files also shorten training (`train` block and iteration counts);
remove those settings to train as in the benchmark.

`evaluation.cell.classification_markers` lists the markers that passed the
positivity-label quality control (`gmm_marker_qc.csv` of the preprocessing);
continuous metrics use all channels.

## 4. What each evaluation needs

| Evaluation | Required from the dataset |
| --- | --- |
| Image metrics | patches, targets, splits |
| Cell PCC | cell masks, `cell_annotations.csv` with measured intensities |
| Cell F1, balanced accuracy, AUROC, AUPRC | `<marker>_pos` labels, gating-valid markers, validation split |
| Cell types, compartments, composition | `cell_type` annotations on cells of all splits, class merge map, lineage markers, `x,y` |
| Neighborhoods | `neighborhood` annotations |
| Enrichment | `cell_type`, `x,y` |
| Cross-type L function, niches | `<marker>_pos` for a primary and immune markers, `x,y`, pixel size |
| Spatial scale | `x,y` and measured intensities of test cells |
| Robustness (transfer) | the shared markers between source and target dataset |

Datasets submitted to the benchmark need a public source with a license that
permits redistribution of the derived files; see [CONTRIBUTING.md](../CONTRIBUTING.md).
