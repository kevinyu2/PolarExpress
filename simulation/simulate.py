"""Simulate transcript coordinates from Xenium masks, labels and cell totals.

Run from the repository root with numpy, shapely >= 2.1, pyarrow, zarr and rasterio:
    python simulation/simulate.py testing/synthetic_xenium testing/simulation/prevalence.csv testing/simulation/rules.csv testing/simulation/transcripts.parquet --seed 42

The input folder supplies cells.zarr.zip, cells.parquet (cell_id, transcript_counts)
and graph clusters. Override clusters with --labels CSV (cell_id,cell_type).
Prevalence CSV columns are gene and one probability column per type, each
summing to one. Rules CSV columns are gene,source,target,m,mu. Give m once
per gene/source, independent of target. Missing rules mean no polarization.
For each transcript, try available targets in file order until one succeeds.
Distance is to the nearest qualifying source arc for that target type.

Contacts start within 2 micrometers and bridge gaps staying within 3.
After assigning contested stretches, require 3 micrometers of close length.
Output coordinates and both decay lengths are in micrometers.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import shapely as shp

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "distribution_plots"), str(ROOT / "models/simple_permutation")]
from boundaries import CONTACT, cell_regions
from xenium import read_labels, read_masks


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def read_genes(matrix, rules, types):
    data = list(rows(matrix))
    genes = [row["gene"] for row in data]
    if not genes or len(set(genes)) != len(genes) or not all(genes):
        raise ValueError("Provide one prevalence row per named gene.")
    prevalence = {}
    for label in types:
        p = np.array([float(row[label]) for row in data])
        if not np.all(p >= 0) or not np.isclose(p.sum(), 1, rtol=1e-8):
            raise ValueError(f"Prevalences for {label} must be nonnegative and sum to one.")
        prevalence[label] = p / p.sum()

    membrane, directions = {}, defaultdict(list)
    for row in rows(rules):
        key = row["gene"], row["source"]
        target = row["target"]
        if key[0] not in genes or key[1] not in data[0] or (target and target not in data[0]):
            raise ValueError(f"Unknown gene or type in {row}")
        if row["m"]:
            m = float(row["m"])
            if key in membrane or not 0 <= m <= 1:
                raise ValueError(f"Expected one membrane probability per gene and source: {row}")
            membrane[key] = m
        if target or row["mu"]:
            mu = float(row["mu"])
            if not target or not 0 <= mu <= 1:
                raise ValueError(f"Invalid directional rule: {row}")
            directions[key].append((target, mu))
    return genes, prevalence, membrane, directions


def contacts(regions, cells, labels):
    groups = defaultdict(list)
    for arc, owner in regions:
        if owner is None:
            continue
        # The model already resolves overlaps and bridges gaps. Apply the
        # simulator's stricter minimum to close length, excluding bridged gaps.
        close = arc.intersection(cells[owner].boundary.buffer(CONTACT))
        if close.length >= 3 - 1e-9:
            groups[labels[owner]].append(arc)
    return {label: shp.union_all(arcs) for label, arcs in groups.items()}


def place(rng, n, cell, membrane, contact, lambda_mem, lambda_dir):
    """Rejection sample from the continuous density, whose maximum is <= 1."""
    bounds = np.array(cell.bounds).reshape(2, 2)
    xy = np.empty((n, 2))
    filled = 0
    while filled < n:
        candidates = rng.uniform(*bounds, size=(max(32, 2 * (n - filled)), 2))
        inside = candidates[shp.contains_xy(cell, *candidates.T)]
        if membrane or contact is not None:
            points = shp.points(inside)
            penalty = np.zeros(len(points))
            if membrane:
                penalty += shp.distance(points, cell.boundary) / lambda_mem
            if contact is not None:
                penalty += shp.distance(points, contact) / lambda_dir
            inside = inside[rng.random(len(points)) < np.exp(-penalty)]
        accepted = inside[:n - filled]
        xy[filled:filled + len(accepted)] = accepted
        filled += len(accepted)
    return xy


def simulate(folder, matrix, rules, output, labels=None, gene_mean=5,
             lambda_mem=1, lambda_dir=3, seed=None):
    if not np.isfinite([gene_mean, lambda_mem, lambda_dir]).all() or (
            gene_mean < 0 or min(lambda_mem, lambda_dir) <= 0):
        raise ValueError("Use a finite nonnegative mean and finite positive decay lengths.")
    if output.resolve() in {p.resolve() for p in (folder / "transcripts.parquet", folder / "cells.parquet", folder / "cells.zarr.zip", matrix, rules, labels) if p}:
        raise ValueError("Choose an output path separate from the input data.")
    rng = np.random.default_rng(seed)
    labels, _ = read_labels(folder, labels)
    cells, _ = read_masks(folder, None, include_nuclei=False)
    table = pq.read_table(folder / "cells.parquet", columns=["cell_id", "transcript_counts"])
    ids = table["cell_id"].cast(pa.string()).to_pylist()
    counts = dict(zip(ids, table["transcript_counts"].to_pylist()))
    if cells.keys() - labels.keys() or cells.keys() - counts.keys():
        raise ValueError("Every segmented cell needs a label and transcript count.")
    genes, prevalence, membrane, directions = read_genes(
        matrix, rules, {labels[c] for c in cells})
    total = sum(counts[c] for c in cells)
    if total <= 0:
        raise ValueError("Scaling requires a positive total transcript count.")
    scale = gene_mean * len(genes) * len(cells) / total

    schema = pa.schema([("cell_id", pa.string()), ("feature_name", pa.string()),
                        ("x_location", pa.float64()), ("y_location", pa.float64())])
    pending = []
    with pq.ParquetWriter(output, schema) as writer:
        for cid, regions in cell_regions(cells, cells):
            cell, label = cells[cid], labels[cid]
            targets = contacts(regions, cells, labels)
            size = rng.poisson(counts[cid] * scale)
            for gene, n in zip(genes, rng.multinomial(size, prevalence[label])):
                if not n:
                    continue
                key = gene, label
                mem = rng.random(n) < membrane.get(key, 0)
                remaining = np.ones(n, dtype=bool)
                for target, mu in [*directions.get(key, ()), (None, 1)]:
                    if target is not None and target not in targets:
                        continue
                    selected = remaining & (rng.random(n) < mu)
                    remaining[selected] = False
                    for polarized in (False, True):
                        amount = np.count_nonzero(selected & (mem == polarized))
                        if amount:
                            xy = place(rng, amount, cell, polarized, targets.get(target),
                                       lambda_mem, lambda_dir)
                            pending.extend((cid, gene, x, y) for x, y in xy)
                    if not remaining.any():
                        break
            if len(pending) >= 65536:
                writer.write_table(pa.Table.from_arrays(list(zip(*pending)), schema=schema))
                pending.clear()
        if pending:
            writer.write_table(pa.Table.from_arrays(list(zip(*pending)), schema=schema))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "matrix", "rules", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--gene-mean", type=float, default=5)
    parser.add_argument("--lambda-mem", type=float, default=1)
    parser.add_argument("--lambda-dir", type=float, default=3)
    parser.add_argument("--seed", type=int)
    simulate(**vars(parser.parse_args()))


