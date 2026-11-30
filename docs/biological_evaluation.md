# Biological evaluation

`python -m heprobench biology` tests whether predicted cell intensities support
the analyses usually run on measured multiplexed images. The code is in
[`heprobench/biology/`](../heprobench/biology).

```bash
python -m heprobench biology --config configs/crc_codex_demo/biology.json
python -m heprobench biology --config <biology.json> --stage celltypes --stage enrichment
```

| Stage | Analysis |
| --- | --- |
| `celltypes` | cell types from a classifier trained on measured intensities, compared with reference annotations; tissue compartments, composition and cellular neighborhoods |
| `enrichment` | neighborhood enrichment between cell types |
| `spatial` | cross-type L function and niches of marker-positive cells |
| `scale` | agreement of predicted and measured intensities averaged over tiles of 1 to 64 cells |

## Inputs

- `reference.cells`: one row per cell with `slide_name`, `global_cell_id`,
  `split`, `x`, `y`, the measured cell-mean intensity of each marker,
  `cell_type`, optionally `neighborhood`, and `<marker>_pos` for the spatial
  stage.
- `predictions.<method>`: `cell_metrics/cell_values_test.csv` written by
  `heprobench evaluate`, and for the spatial stage `readout` =
  `cell_metrics/cell_xgb_predictions_test.csv`.

[`configs/crc_codex_demo/biology.json`](../configs/crc_codex_demo/biology.json)
is the configuration of the CRC-CODEX demo. Results are written as CSV
tables (`celltype_summary.csv`, `neighborhood_summary.csv`,
`enrichment_summary.csv`, `spatial_summary.csv`, `scale_summary.csv` and
per-region tables).
