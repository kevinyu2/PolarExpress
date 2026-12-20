"""Filter existing significant triplets by expression, enrichment, and z-score."""

import argparse
import math
from pathlib import Path

import pandas as pd


KEYS = ["focal_type", "neighbor_type", "gene"]


def expression_means(results_dir, triplets, xenium_folder):
    """Mean whole-cell Q20 count over all eligible focal cells for each triplet."""
    import h5py
    import numpy as np

    cell_columns = [*KEYS, "cell_id"]
    cells = pd.read_csv(results_dir / "significant_triplet_cells.csv", usecols=cell_columns,
                        dtype="string", keep_default_na=False)
    members = cells.merge(triplets[KEYS], on=KEYS, validate="many_to_one").drop_duplicates(cell_columns)
    if members.empty:
        raise ValueError("No eligible cells match the selected triplets in significant_triplet_cells.csv")
    queries = members[["cell_id", "gene"]].drop_duplicates().copy()
    cell_index, wanted_cells = pd.factorize(queries["cell_id"], sort=False)
    gene_index, wanted_genes = pd.factorize(queries["gene"], sort=False)

    with h5py.File(xenium_folder / "cell_feature_matrix.h5", "r") as handle:
        matrix = handle["matrix"]
        columns = pd.Index(matrix["barcodes"].asstr()[:]).get_indexer(wanted_cells)
        if (columns < 0).any():
            missing = ", ".join(wanted_cells[columns < 0][:5])
            raise ValueError(f"Cell barcodes missing from the Xenium matrix: {missing}. Check the region folder.")

        features = matrix["features"]
        is_gene = features["feature_type"].asstr()[:] == "Gene Expression"
        name_codes = wanted_genes.get_indexer(features["name"].asstr()[:])
        rows = np.flatnonzero(is_gene & (name_codes >= 0))
        found = np.bincount(name_codes[rows], minlength=len(wanted_genes))
        if (found == 0).any():
            missing = ", ".join(wanted_genes[found == 0][:5])
            raise ValueError(f"Genes missing from the Xenium matrix: {missing}. Check the matching gene panel.")

        # Stream the count matrix in cell blocks and store only counts for requested cell–gene pairs.
        offsets = matrix["indptr"][:].astype(np.int64)
        feature_to_gene = np.full(len(is_gene), -1, dtype=np.int64)
        feature_to_gene[rows] = name_codes[rows]
        n_genes = len(wanted_genes)
        keys = columns[cell_index] * n_genes + gene_index
        order = np.argsort(keys)
        keys = keys[order]
        counts = np.zeros(len(queries), dtype=np.int64)
        for first in np.unique(columns // 8192) * 8192:
            stop = min(first + 8192, len(offsets) - 1)
            entries = slice(offsets[first], offsets[stop])
            genes = feature_to_gene[matrix["indices"][entries]]
            keep = genes >= 0
            cols = np.repeat(np.arange(first, stop), np.diff(offsets[first:stop + 1]))
            entry_keys = cols[keep] * n_genes + genes[keep]
            positions = np.searchsorted(keys, entry_keys)
            present = (positions < len(keys)) & (keys[np.minimum(positions, len(keys) - 1)] == entry_keys)
            np.add.at(counts, order[positions[present]], matrix["data"][entries][keep][present])

    queries["count"] = counts
    return (members.merge(queries, on=["cell_id", "gene"], validate="many_to_one")
            .groupby(KEYS)["count"].mean().rename("mean_expression"))


def filter_results(results_dir, *, xenium_folder=None, min_mean_expression=None,
                   min_enrichment=None, min_z=None, min_abs_z=None):
    if min_mean_expression is not None and xenium_folder is None:
        raise ValueError("--min-mean-expression requires --xenium-folder for the matching region")
    triplets = pd.read_csv(results_dir / "significant_triplets.csv", dtype={key: "string" for key in KEYS},
                           keep_default_na=False, na_values={"enrichment": [""], "permutation_z": [""]})
    if min_enrichment is not None:
        triplets = triplets[triplets["enrichment"] >= min_enrichment]
    if min_z is not None:
        triplets = triplets[triplets["permutation_z"] >= min_z]
    if min_abs_z is not None:
        triplets = triplets[triplets["permutation_z"].abs() >= min_abs_z]
    if xenium_folder is not None:
        if triplets.empty:
            triplets = triplets.assign(mean_expression=pd.Series(dtype=float))
        else:
            means = expression_means(results_dir, triplets, xenium_folder)
            triplets = triplets.merge(means.reset_index(), on=KEYS, how="left", validate="one_to_one")
            if triplets["mean_expression"].isna().any():
                raise ValueError("Some triplets have no matching cells in significant_triplet_cells.csv")
        if min_mean_expression is not None:
            triplets = triplets[triplets["mean_expression"] >= min_mean_expression]
    return triplets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path, help="Directory with the model's significant-triplet CSVs")
    parser.add_argument("--xenium-folder", type=Path, help="Xenium region used for the model run")
    parser.add_argument("--min-mean-expression", type=float, help="Minimum mean whole-cell gene count")
    parser.add_argument("--min-enrichment", type=float, help="Minimum observed-to-expected fold enrichment")
    z = parser.add_mutually_exclusive_group()
    z.add_argument("--min-z", type=float, help="Minimum signed permutation z-score")
    z.add_argument("--min-abs-z", type=float, help="Minimum absolute permutation z-score")
    parser.add_argument("--output", type=Path, help="Destination CSV (default: filtered_triplets.csv in results_dir)")
    args = parser.parse_args()
    for name in ("min_mean_expression", "min_enrichment", "min_z", "min_abs_z"):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or (name != "min_z" and value < 0)):
            parser.error(f"Invalid threshold for --{name.replace('_', '-')}: {value}")
    output = args.output or args.results_dir / "filtered_triplets.csv"
    if output.resolve() in {(args.results_dir / name).resolve() for name in
                            ("significant_triplets.csv", "significant_triplet_cells.csv")}:
        parser.error("Choose an output path distinct from the model's input CSVs")
    try:
        triplets = filter_results(args.results_dir, xenium_folder=args.xenium_folder,
                                  min_mean_expression=args.min_mean_expression, min_enrichment=args.min_enrichment,
                                  min_z=args.min_z, min_abs_z=args.min_abs_z)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    output.parent.mkdir(parents=True, exist_ok=True)
    triplets.to_csv(output, index=False)
    print(f"Wrote {len(triplets):,} triplets to {output}")


if __name__ == "__main__":
    main()
