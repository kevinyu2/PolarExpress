# Simple directional permutation test

Run from the PolarExpress checkout with the `polarexpress` environment active. The model uses the plotting dependencies and SciPy. Install missing dependencies with `python -m pip install -r distribution_plots/requirements.txt scipy`. To run the permutations on a GPU, use `--device gpu` with CuPy and a CUDA runtime compatible with the GPU node's NVIDIA driver. The program checks GPU initialization before loading Xenium files. The default `--device auto` uses CPU if that check fails.

```bash
python models/simple_permutation/run.py /path/to/xenium-output \
  --output-dir /path/to/permutation-results \
  --permutations 1000 --boundary-exclusion-um 0
```

For a full region on Argo, activate `polarexpress` and submit from the checkout:

```bash
sbatch models/simple_permutation/run.sbatch /path/to/xenium-output \
  --output-dir /path/to/permutation-results \
  --permutations 1000 --boundary-exclusion-um 0 --device cpu
```

The wrapper passes the model arguments through unchanged. See `run.sbatch` for the preset resources and override them with `sbatch` flags before the script path. The job log is `slurm-polar-permutation-<job_id>.out`. Set `PYTHON_BIN` to select a different interpreter or `POLAREXPRESS_DIR` for a different checkout.

For the closed-form path, use up to 10 CPU workers in one Slurm job:

```bash
sbatch --cpus-per-task=10 models/simple_permutation/run.sbatch /path/to/xenium-output \
  --output-dir /path/to/analytic-results --no-simulation
```

The model uses the Slurm CPU allocation, capped at 10, unless you set a lower `--workers`. Outside Slurm it defaults to one worker. Workers share the same neighbor index and handle different focal-cell batches, transcript groups, and ordered type pairs. Each type pair still tests all genes together with sparse matrices. Benjamini–Hochberg runs once after results are collected. GPU simulation evaluates one pair at a time on the device, with the geometry and transcript counting still on CPU.

Labels default to the Xenium graph clusters. Pass `--labels labels.csv` for a CSV with `cell_id` and `cell_type` columns. Use `--label-column` for a different column name.

## Boundary assignment

The model reconstructs the cell perimeters from the original Xenium masks. A boundary section starts with stretches within 2 µm of a neighbor. Stretches are joined across gaps where separation stays at or below 3 µm. Contested sections go to the nearest neighbor, regardless of its label. Ties between competing neighbors are open. The code locates changes in ownership along contested arcs to within 0.02 µm of perimeter length. After resolving ownership, each contact needs at least 1 µm of arc within the 2 µm threshold. Every remaining contiguous stretch is a separate open region. A contact to an unannotated cell stays a separate region and can be shuffled as a non-target region.

Each gene transcript is assigned to the nearest section of its own cell perimeter in XY. Ties between transcript positions and two section boundaries use the first section in perimeter order. The model uses native Xenium transcript-to-cell assignments, excludes coordinates outside the assigned mask, and defaults to QV ≥ 20. Set `--boundary-exclusion-um X` to remove transcripts less than `X` µm from the cell perimeter before counting. The default of `0` retains transcripts on the perimeter. Counts use one sparse row per region and a single stratum per cell.

## Overlapping boundary bands

Use `--region-method bands` to give each transcript membership in every segment band it falls within. The default band width is **3 µm**. Use `--band-width-um` to change it. This mode uses the same 2 µm contact, 3 µm stitch, and 1 µm minimum contact rules as the nearest-segment mode. Transcripts outside all bands or closer to the perimeter than `--boundary-exclusion-um` are excluded. Cell totals and expected counts use the remaining transcripts. Each unique segment membership set within a cell forms an atom. The target-facing count uses the union of all target bands, so a transcript shared by two target bands contributes once.

```bash
sbatch models/simple_permutation/run.sbatch "$region" \
  --region-method bands --no-simulation \
  --band-cache permutation_results/region1_bands_3um.npz \
  --output-dir permutation_results/region1_bands_3um_moments
```

Omit `--no-simulation` for empirical permutations and give that run a separate `--output-dir`. The same `--band-cache` reuses atom counts across both modes. The cache is keyed to the source files, labels, QV, band width, and boundary exclusion. Use a different cache path when those change. No depth bins are used.

Band simulation defaults to one pair worker to limit peak memory. `--workers` still controls preprocessing. Set `--pair-workers` to increase pair concurrency on CPU when memory allows. Band runs keep summary statistics across pairs and reconstruct eligible-cell counts only for the genes written to the final report.

The moments mode enumerates every target-segment subset in a cell unless the number of subsets exceeds `--max-labelings` (2,000 by default). Above the cap it samples that many subsets and estimates the per-cell variance from those draws. Both modes shuffle whole segments and keep the number of target segments fixed within each cell. In the empirical mode, two-sided tails are centered on the null mean calculated from each atom's probability of intersecting a random target subset. In the moments mode, the two-sided p-value is a normal approximation. `all_triplets.csv` includes the two null moments, the number of cells sampled at the cap, and blank p, q, and z values for zero-variance tests. BH adjusts the remaining tests together.

## Inspect individual cells

Use a native Xenium barcode from `cells.parquet`, Explorer, or `significant_triplet_cells.csv` in the same region. Repeat `--cell-id` to inspect several cells in one pass.

```bash
python models/simple_permutation/inspect_boundaries.py /path/to/xenium-output \
  --cell-id YOUR_XENIUM_BARCODE --output-dir boundary_checks --explorer
```

The command reads the original masks to find potential neighbors, then builds sections only for the chosen cells. It skips transcript counting and testing. Each PNG shows the model's perimeter stretches, dashed open stretches, neighbor outlines in gray, and the nearest-section assignment sampled on a display grid. The legend gives neighbor labels, cell IDs, and arc lengths. The shading is a visualization of how transcripts would be assigned. The statistical model uses the original transcript coordinates.

With `--explorer`, the script also writes GeoJSON polygons from the display grid in stitched morphology image pixels. In Xenium Explorer v4.1 or later, open the same experiment, choose **Annotations → Import**, select the `.geojson` file, and align it to the **Xenium In Situ morphology image**.

## Test and outputs

For each ordered `A → B`, including `A → A`, a cell of type `A` is eligible if it has at least one `B` region and at least one other region. Open regions and zero-transcript regions take part in the permutation. Within cell `i`, the expected count for gene `g` is `all copies of g in i × fraction of all transcripts in i facing B`. The pooled enrichment is the sum of observed counts divided by the sum of those within-cell expectations. Cells with zero eligible transcripts contribute zero observed and expected counts.

Each draw selects the same number of target regions in each cell uniformly without replacement. The test recomputes observed minus expected and uses two-sided Monte Carlo p-values with a plus-one correction. Benjamini–Hochberg covers every gene for every ordered pair with eligible cells. The defaults are 1,000 draws, seed 0, and reporting at raw `p ≤ 0.01`. With 1,000 draws the smallest attainable p-value is `1/1001`.

With `--no-simulation`, let `e_r` be observed minus expected in region `r`, and let `R` and `k` be the number of regions and B-facing regions in its cell. The null mean is zero because the regional excesses sum to zero in each cell. Its variance is the sum across cells of `k * (R - k) / (R * (R - 1)) * sum(e_r²)`. The reported z-score uses those exact moments, and the two-sided p-value uses a normal approximation. With few informative cells or a dominant clump, the approximation can differ from the empirical permutation tail. Use distinct output directories for the two modes when comparing runs.

- `significant_triplets.csv` contains the focal label, neighbor label, gene, eligible-cell count, observed and expected counts, enrichment, p-value, q-value, and permutation z-score.
- `significant_triplet_cells.csv` contains each significant triplet and every eligible focal cell, with its observed and expected counts and enrichment. `cell_id` is the native Xenium barcode within the input region and can be joined to `cells.parquet` or the original label CSV. Enrichment is blank when expected is zero. A z-score is blank when the permutation variance is zero.

## Screen by raw p-value

By default the model selects triplets and eligible-cell rows using unadjusted p-values, with a cutoff of 0.01. Change the cutoff with `--alpha`. Both p- and BH q-values are still calculated across the full family and reported in the CSV. Use `--significance bh` to select by q-value, with a default cutoff of 0.05. Use separate output directories to compare reports.

```bash
sbatch models/simple_permutation/run.sbatch "$region" \
  --output-dir permutation_results/region1_raw_p01 \
  --device cpu --permutations 1000
```

## Filter an existing run

```bash
python models/simple_permutation/filter_results.py /path/to/permutation-results \
  --xenium-folder /path/to/xenium-output \
  --min-mean-expression 2 --min-enrichment 1.5 --min-z 2
```

The script writes `filtered_triplets.csv` by default. Pass `--output` to pick a different file. Each filter is optional. Use `--min-abs-z` to retain strong scores in either direction. Supplying the matching Xenium folder adds `mean_expression`, the mean whole-cell Q20 gene count across all eligible focal cells for the triplet, including zeros. This uses `cell_feature_matrix.h5` before the model's boundary exclusion. Enrichment and z-score filters can run directly from the results directory. The script uses pandas and needs h5py when loading expression.
