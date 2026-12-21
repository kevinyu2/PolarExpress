# Synthetic nearest-boundary check

This slice has 36 repeatable A–B–C neighborhoods and one focal cell with many boundary sections. All cells, expression counts, and images are generated. Both null modes use a single shared count table and a fixed random seed.

- `TowardB` and `TowardC` have planted directional enrichment across the 36 A cells.
- `BalancedClump` is concentrated in one section per A cell, with clumps equally distributed across the four sections over all A cells.
- `SingleClump` sits entirely on the one B-facing section of a single cell, so its exact empirical p-value is one divided by that cell's number of sections. This lets you see how a large z-score can coexist with a substantial permutation tail.
- `Uniform` and `Background` fill out the region totals. The fixed totals let you check the expected counts directly.

Open `all_triplets.csv` for observed and expected counts, enrichment, analytic and simulated z, p and BH q values. The report includes every tested triplet and the Monte Carlo p-value floor. Blank z-scores indicate zero null variance. `preview.png` shows the planted and single-clump examples.

To try the desktop viewer, open `synthetic_xenium/experiment.xenium` in Xenium Explorer and keep the folder together. It contains a synthetic pyramidal OME-TIFF plus Zarr files generated from the documented Xenium layout. The desktop import has not been verified. The PNG and the Parquet file can be viewed independently. See the [10x Zarr format reference](https://www.10xgenomics.com/support/software/xenium-onboard-analysis/3.2/advanced/xoa-output-zarr).

Regenerate from the repository root with the model dependencies and `tifffile` installed:

```bash
python testing/run_synthetic.py --permutations 1000
```

The moments method uses a normal approximation for tails. The simulation counts discrete tail events, with a minimum p-value of `1 / (permutations + 1)`. Check z-score agreement separately from p-value agreement. On a full slice, BH uses the entire family of tested triplets and can reject zero even when many raw permutation p-values hit that minimum.

## Overlapping-band comparison

```bash
python testing/run_band_comparison.py --permutations 1000
```

`bands/all_triplets_3um.csv` and `bands/all_triplets_3nm.csv` report every triplet with both methods' null mean, variance, z, p, and BH q values. The 3 µm run matches the model's default. The literal 3 nm run uses the same generated fixture, with positions deliberately close enough to the perimeter to make that width informative.

`OverlapMarker` contributes 12 transcripts per A cell at a junction between a B-facing section and an open section. The checks verify that all 432 copies belong to both bands, that the B-facing union counts each copy once, and that the moment calculation matches the known nonzero null mean and variance. The shared synthetic viewer bundle is at `bands/synthetic_xenium/experiment.xenium`. As with the nearest-boundary fixture, desktop import has not been verified.
