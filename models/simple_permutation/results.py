"""Report significant triplets and their eligible cells."""

import csv

import numpy as np

from permutation import bh_adjust, ratio


def triplet_rows(table, pairs, alpha):
    if not pairs:
        return
    q = bh_adjust(np.concatenate([pair.p for pair in pairs])).reshape(len(pairs), len(table.genes))
    for pair, q_values in zip(pairs, q):
        genes = np.flatnonzero(q_values <= alpha)
        if not genes.size:
            continue
        observed, expected = pair.observed[genes], pair.expected[genes]
        observed_cell = pair.observed_by_cell[:, genes].toarray()
        expected_cell = pair.expected_by_cell[:, genes].toarray()
        cell_enrichment = ratio(observed_cell, expected_cell)
        enrichment = ratio(observed, expected)
        for col, gene in enumerate(genes):
            triplet = [pair.focal, pair.neighbor, table.genes[gene]]
            row = [*triplet, len(pair.cells), observed[col], expected[col], enrichment[col],
                   pair.p[gene], q_values[gene], pair.z[gene]]
            examples = zip(pair.cells, observed_cell[:, col], expected_cell[:, col], cell_enrichment[:, col])
            yield row, ([*triplet, table.cell_ids[cell], obs, exp, fold]
                        for cell, obs, exp, fold in examples)


def csv_row(values):
    return ["" if isinstance(value, (float, np.floating)) and not np.isfinite(value) else value
            for value in values]


def write_results(directory, table, pairs, alpha):
    directory.mkdir(parents=True, exist_ok=True)
    keys = ["focal_type", "neighbor_type", "gene"]
    significant = 0
    with (directory / "significant_triplets.csv").open("w", newline="", encoding="utf-8") as triplets, \
         (directory / "significant_triplet_cells.csv").open("w", newline="", encoding="utf-8") as cells:
        triplet_writer, cell_writer = csv.writer(triplets), csv.writer(cells)
        triplet_writer.writerow([*keys, "eligible_cells", "observed", "expected", "enrichment", "p", "q",
                                 "permutation_z"])
        cell_writer.writerow([*keys, "cell_id", "observed", "expected", "enrichment"])
        for row, cell_rows in triplet_rows(table, pairs, alpha):
            triplet_writer.writerow(csv_row(row))
            cell_writer.writerows(csv_row(cell_row) for cell_row in cell_rows)
            significant += 1
    return significant
