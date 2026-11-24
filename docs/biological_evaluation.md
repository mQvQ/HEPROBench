# Biological evaluation

`python -m heprobench biology --config <biology.json>` evaluates whether
predicted cell intensities support the analyses usually run on measured
multiplexed images: cell typing against reference annotations, cellular
neighborhoods, neighborhood enrichment, marker-defined spatial statistics, and
agreement across spatial scales. The code is in
[`heprobench/biology/`](../heprobench/biology); a complete synthetic example is
[`heprobench/biology/synthetic.py`](../heprobench/biology/synthetic.py) and the
CRC-CODEX demo configuration is
[`configs/crc_codex_demo/biology.json`](../configs/crc_codex_demo/biology.json).

```bash
python -m heprobench biology --config configs/crc_codex_demo/biology.json
python -m heprobench biology --config <biology.json> --stage celltypes --stage enrichment
```

## Inputs

**Reference cells** (`reference.cells`, CSV or Parquet): one row per cell of
every split, with the columns

| Column (default name) | Content |
| --- | --- |
| `slide_name` | region (TMA core or field of view) |
| `global_cell_id` | cell ID, unique within the region |
| `split` | `train`, `valid` or `test` |
| `x`, `y` | centroid in pixels of the registered image |
| one column per marker | measured cell-mean intensity |
| `cell_type` | annotated cell type; empty for cells without an annotation |
| `neighborhood` | annotated cellular neighborhood (optional) |
| `<marker>_pos` | binary positivity labels (spatial stage only) |
| grouping columns | e.g. `tma`; any column named in `cell_types.rank_groups` |

Column names can be remapped under `reference.columns`.

**Predictions** (`predictions.<method>`): the test-cell table written by
`heprobench evaluate` (`cell_metrics/cell_values_test.csv`, columns
`pred_<marker>`), or a plain table (`"format": "table"`) with `region`,
`cell_id` and one column per marker. For the spatial stage, `readout` points to
`cell_metrics/cell_xgb_predictions_test.csv` (per-cell probabilities of the
marker readout).

Annotations published in another coordinate table can be transferred to the
benchmark cells with `heprobench.biology.matching.match_region` (mutual nearest
neighbors within a radius, after a per-region translation refinement).

## Cell types (`celltypes`)

1. Annotated labels are merged into evaluation classes (`cell_types.classes`);
   labels in `cell_types.excluded` (artifacts, undefined or mixed clusters) are
   not scored but stay in the spatial graphs.
2. Features are the percentile ranks of the measured intensities of the
   lineage markers (`cell_types.markers`) within each group of
   `cell_types.rank_groups` (for CRC-CODEX: split and TMA). Training and
   validation ranks are taken over all finite cells of the group; test ranks
   over the test cells of the group, separately for the measured table and for
   each method's predicted table.
3. An XGBoost classifier (multi-class soft-probability, learning rate 0.05,
   depth 6, subsample and column subsample 0.8, minimum child weight 5,
   L2 1, up to 2,000 trees with early stopping after 30 rounds on the
   validation log-loss) is trained on annotated training cells and applied
   without change to the measured test intensities (the upper bound,
   `upper_bound`) and to each method's predicted intensities.
4. Test regions with at least `min_region_cells` (200) annotated cells are
   scored: Cohen's κ per region and its mean over regions, pooled κ,
   macro-F1 over classes with at least 20 annotated cells, per-class F1, and
   95% CIs from 1,000 bootstrap resamples of regions.
5. Levels: κ after merging classes into `compartments` (for CRC-CODEX tumor,
   immune and stromal cells) and κ among the classes of
   `subtype_compartments` (cells annotated and predicted within these classes).
6. Composition: per region, the proportion of each class among the scored
   cells, compared between predicted and annotated labels by Spearman
   correlation across regions and averaged over classes.
7. Controls: labels permuted within regions (`permutations` repeats) and the
   majority class of the training cells.

## Cellular neighborhoods (`celltypes`, with `neighborhoods`)

For each cell, the class fractions among the cell and its nine nearest
neighbors (`k = 10` including the cell) are computed on all annotated cells of
the region; neighbors with an excluded type are not counted. Centroids of these
compositions are computed for each annotated neighborhood in
`neighborhoods.kept` from the annotated cell types of training cells. Test cells
are assigned to the nearest centroid using annotated cell types, the upper
bound and each method's predicted cell types, and compared with the annotated
neighborhood (κ, macro-F1, F1 per neighborhood).

## Neighborhood enrichment (`enrichment`)

On a directed 10-nearest-neighbor graph (index cell excluded), the enrichment
of class b around class a is `log2((O_ab + 0.5) / (E_ab + 0.5))`, where `O_ab`
is the observed number of edges (symmetrized) and `E_ab` the mean over 1,000
permutations of the labels within the region. Pairs are scored when both
classes have at least 10 reference cells and the reference expectation is at
least 5 edges. Per region, predicted and reference enrichment are compared by
Spearman correlation over pairs, by the ratio of mean absolute enrichment
(strength), by the sign agreement of significant pairs and by the mean absolute
error; the summary is the mean of the region correlations and the median of the
region strength ratios.

## Marker-defined spatial statistics (`spatial`)

Positivity comes from the reference labels (`<marker>_pos`) and from each
method's readout probabilities (threshold 0.5). `spatial.markers` lists a
primary marker (e.g. Pan-CK) followed by immune markers.

- **Cross-type L function** between cells positive for the primary marker and
  each immune marker, with the rectangular translation edge correction,
  compared by the mean absolute difference of `L(r) − r` over r = 5–50 µm.
- **Niches** among the 8 nearest neighbors of each cell: primary-rich when the
  primary fraction is ≥ 0.5 and the largest immune fraction < 0.25;
  immune-rich when the primary fraction is < 0.25 and the largest immune
  fraction ≥ 0.5; mixed when both are ≥ 0.25; other otherwise. Predicted
  niches are compared with the reference by accuracy and κ, next to the
  accuracy of the majority niche.

## Spatial scale (`scale`)

The test cells of each region are grouped into non-overlapping square tiles
whose side is chosen so that the median number of cells per occupied tile is
closest to k (1, 4, 16, 64; log-scale bisection). Tiles with fewer than
⌈k/4⌉ cells are dropped. Predicted and measured intensities are averaged per
tile and correlated within the region (Pearson; at least 10 tiles), then
averaged over regions and markers. Nuclear channels are excluded. Controls on
the same tiles: the number of cells per tile as predictor, and predicted cells
permuted within the region before tiling.

## Outputs

```text
<output_dir>/
  celltype_summary.csv        κ, macro-F1, CIs, composition ρ, controls per variant
  celltype_levels.csv         class, compartment and subtype κ
  celltype_per_region.csv     κ and macro-F1 per region
  celltype_f1_per_class.csv
  celltype_report.json        classes, eligible regions, classifier, pooled confusions
  neighborhood_summary.csv    κ and macro-F1 for annotated types, upper bound, methods
  neighborhood_f1.csv
  neighborhood_centroids.json
  enrichment_pairs.csv        per region and class pair
  enrichment_per_region.csv
  enrichment_summary.csv      ρ, strength ratio, sign agreement, MAE
  cross_l.csv, niches_per_region.csv, spatial_summary.csv
  scale_per_region.csv, scale_summary.csv
  classifier.json             the frozen cell-type classifier
```

## Analyses that need other data

The following analyses of the article use the functions above or the clinical
modules but need inputs that are not part of the public benchmark datasets:
marker co-expression within reference lineages and prevalence strata (reference
positivity labels of the dataset), and the HEMIT transfer (models trained on
CRC-CODEX applied to HEMIT; cell types defined by Pan-CK and CD3 positivity).
