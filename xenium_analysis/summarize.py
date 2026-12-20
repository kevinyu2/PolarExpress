"""Summarize onboard graph clusters and gene counts for each Xenium region."""

import argparse
import csv
import sys
from pathlib import Path

import h5py
import numpy as np


RUN_DIR = Path("/Genomics/pritykinlab/share/lynch_lab_spatial/tumor_ln_data/10xdata/20251031__184337__20251031")
MATRIX_FILE = "cell_feature_matrix.h5"


def cluster_labels(region):
    clustering = region / "analysis" / "clustering"
    for method in ("gene_expression_graphclust", "graphclust"):
        source = clustering / method / "clusters.csv"
        if source.is_file():
            break
    else:
        print(f"{region.name}: no graph-cluster CSV. Reporting all cells as unassigned.", file=sys.stderr)
        return {}

    labels = {}
    with source.open(encoding="utf-8-sig", newline="") as handle:
        rows = csv.DictReader(handle)
        if not {"Barcode", "Cluster"}.issubset(rows.fieldnames or []):
            raise ValueError(f"{source} must have Barcode and Cluster columns")
        for row in rows:
            barcode, label = ((row[field] or "").strip() for field in ("Barcode", "Cluster"))
            if barcode and label:
                if barcode in labels and labels[barcode] != label:
                    raise ValueError(f"Conflicting clusters for {barcode} in {source}")
                labels[barcode] = label
    return labels


def count_region(region):
    labels = cluster_labels(region)
    with h5py.File(region / MATRIX_FILE, "r") as handle:
        matrix = handle["matrix"]
        barcodes = matrix["barcodes"].asstr()[:]
        clusters = sorted({labels[barcode] for barcode in barcodes if barcode in labels},
                          key=lambda label: (0, int(label), label) if label.isdecimal() else (1, label, label))
        unmatched = set(labels).difference(barcodes)
        if unmatched:
            print(f"{region.name}: {len(unmatched)} cluster barcodes absent from the count matrix.", file=sys.stderr)
        cluster_codes = {label: index for index, label in enumerate(clusters)}
        unknown = len(clusters)
        codes = np.fromiter((cluster_codes.get(labels.get(barcode), unknown) for barcode in barcodes),
                            dtype=np.int64, count=len(barcodes))
        cell_counts = np.bincount(codes, minlength=unknown + 1)

        features = matrix["features"]
        is_gene = features["feature_type"].asstr()[:] == "Gene Expression"
        gene_names, gene_ids = np.unique(features["name"].asstr()[:][is_gene], return_inverse=True)
        feature_to_gene = np.full(len(is_gene), -1, dtype=np.int64)
        feature_to_gene[is_gene] = gene_ids
        totals = np.zeros((unknown + 1, len(gene_names)), dtype=np.int64)

        # The H5 stores cells as columns. Stream blocks of columns and keep only the small totals table.
        offsets = matrix["indptr"][:].astype(np.int64)
        for start in range(0, len(barcodes), 8192):
            stop = min(start + 8192, len(barcodes))
            entries = slice(offsets[start], offsets[stop])
            gene = feature_to_gene[matrix["indices"][entries]]
            group = np.repeat(codes[start:stop], np.diff(offsets[start:stop + 1]))
            keep = gene >= 0
            np.add.at(totals, (group[keep], gene[keep]), matrix["data"][entries][keep])
    return gene_names, clusters, cell_counts, totals


def write_summary(path, genes, clusters, cell_counts, totals, top):
    with path.open("w", encoding="utf-8", newline="") as handle:
        out = csv.writer(handle, delimiter="\t")
        out.writerow(["scope", "cluster", "cell_count", "rank", "gene", "transcript_count"])

        def write_group(scope, label, n_cells, counts):
            ranked = np.argsort(-counts, kind="stable")[:top]
            ranked = ranked[counts[ranked] > 0]
            if not len(ranked):
                out.writerow([scope, label, n_cells, "", "", ""])
            for rank, gene in enumerate(ranked, 1):
                out.writerow([scope, label, n_cells, rank, genes[gene], counts[gene]])

        write_group("pooled", "", cell_counts.sum(), totals.sum(axis=0))
        for label, n_cells, counts in zip(clusters, cell_counts, totals):
            write_group("graph_cluster", label, n_cells, counts)
        if cell_counts[-1]:
            write_group("unassigned", "", cell_counts[-1], totals[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", nargs="?", type=Path, default=RUN_DIR,
                        help="Parent of the output-* folders, or a single Xenium output folder")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--top", default=30, type=int)
    args = parser.parse_args()
    if args.top <= 0:
        parser.error("--top must be positive")
    regions = ([args.run_dir] if (args.run_dir / MATRIX_FILE).is_file()
               else sorted(path for path in args.run_dir.glob("output-*") if path.is_dir()))
    if not regions:
        parser.error(f"No Xenium region folders found under {args.run_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    failed = 0
    for region in regions:
        try:
            summary = count_region(region)
            output = args.output_dir / f"{region.name}.tsv"
            write_summary(output, *summary, args.top)
            print(output, flush=True)
        except (OSError, KeyError, ValueError) as error:
            failed += 1
            print(f"{region.name}: {error}", file=sys.stderr)
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
