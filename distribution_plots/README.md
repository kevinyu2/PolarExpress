# Xenium contact distributions

Use Python 3.11 or newer and install `distribution_plots/requirements.txt` in your Python environment. Run from the PolarExpress checkout. On Argo, the checkout is `/Genomics/pritykinlab/kevin/spatial_polarization/PolarExpress`.

Create one row per requested plot. These example cluster IDs and the gene should be replaced with values in your region.

```csv
label_a,label_b,gene
1,2,ACTB
2,2,ACTB
```

```bash
python distribution_plots/plot_distributions.py \
  /path/to/output-XETG00151__0068301__Region_1__20251031__184828 \
  /path/to/requests.csv --output-dir /path/to/plots --rings 20
```

By default the labels are the cluster numbers in `analysis/clustering/gene_expression_graphclust/clusters.csv` (or `graphclust/clusters.csv` on older outputs). Xenium produces these clusters during onboard analysis. To use annotated cell types, pass `--labels cell_types.csv` with `cell_id` and `cell_type` columns. `--label-column` selects a different label column. See the [10x Xenium output documentation](https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/analysis/xoa-output-understanding-outputs).

The two sides of a mixed-label plot share the contact at the center of the x-axis. A same-label plot pools both contact sides and runs from the nuclear edge to the cell boundary. Within each band, a dot represents one side of one contiguous contact. The horizontal spread helps expose overlapping dots. Its vertical position is the normalized transcript abundance. Each focal contact side also contributes a diamond for its outside comparison, plotted with the same normalization as its ring dots.

## Contact and ring geometry

Reconstruct the XY boundaries from the instance masks in `cells.zarr.zip` and use its transform to convert pixels to micrometers. Start with stretches of each perimeter within 2 µm of the partner's perimeter. Join them across a gap when the perimeter separation stays at or below 3 µm throughout that gap. Each merged arc must contain at least 1 µm of perimeter within the 2 µm threshold on each side. Plot only arcs that can be matched uniquely to an opposite arc. See the [10x Xenium Zarr format](https://www.10xgenomics.com/support/software/xenium-onboard-analysis/3.2/advanced/xoa-output-zarr).

Use `--contact-distance` and `--split-distance` to change the two thresholds. For `run_region1.sbatch`, set `CONTACT_DISTANCE_UM` and `SPLIT_DISTANCE_UM` in the shell before submission.

Use the area centroid of the nucleus mask to define the ray directions. For a given ray, let `n` be its exit point on the nuclear mask and `b` its matching point on the contact arc. With `K` rings, the edge at depth `k/K` is `n + (k/K)(b - n)`. Connect these interpolated points across the contact arc, clip to the mask, and use the area between successive edges as the band. The outer band ends at the actual contact arc. The geometry rejects cones with ambiguous perimeter crossings and masks whose nuclear centroid falls outside the nucleus or cell.

## Transcript abundance

For a focal contact, the outside region is the cell area outside the nuclear mask and all contact cones facing the partner label. Areas facing other labels can be part of the outside region. Remove any overlap with the other same-partner-label cones from the focal cone as well. The union of the remaining focal cone and the outside region is the normalization region `E`. A cell side is omitted when either region has effectively zero area or when `E` has no eligible transcripts.

For gene `g`, let `N_g(R)` count its transcripts in ring or outside region `R`. Let `N(E)` be the total of all gene transcripts in `E`, and let `A` denote area. Each score is

```text
score(R, g) = [N_g(R) / N(E)] / [A(R) / A(E)]
```

Use Xenium's transcript-to-cell assignments and XY positions. Apply the same gene-only and QV ≥ 20 filters to numerator and denominator. Ring and outside scores for a focal contact have the same denominator, so their ratio is the ratio of the gene's per-area density in those regions.
