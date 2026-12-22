"""Report significant triplets and their eligible cells."""

import csv

import numpy as np

from permutation import bh_adjust, ratio


def triplet_rows(table, pairs, alpha, *, q=None, report_all=False, significance="bh"):
    if not pairs:
        return
    if q is None:
        q = adjusted_p_values(pairs)
    for pair, q_values in zip(pairs, q):
        selection_values = pair.p if significance == "raw" else q_values
        genes = np.flatnonzero(selection_values <= alpha)
        if not genes.size:
            continue
        observed, expected = pair.observed[genes], pair.expected[genes]
        if pair.cell_count_loader is None:
            observed_cell = pair.observed_by_cell[:, genes]
            expected_cell = pair.expected_by_cell[:, genes]
        else:
            observed_cell, expected_cell = pair.cell_count_loader(genes)
        observed_cell = observed_cell.tocsc()
        expected_cell = expected_cell.tocsc()
        enrichment = ratio(observed, expected)
        for col, gene in enumerate(genes):
            triplet = [pair.focal, pair.neighbor, table.genes[gene]]
            row = [*triplet, len(pair.cells), observed[col], expected[col], enrichment[col],
                   pair.p[gene], q_values[gene], pair.z[gene]]
            if report_all:
                row.extend([pair.null_mean[gene], pair.null_variance[gene], pair.sampled_cells])
            # A raw-p screen can retain many genes. Densify one cell vector at a time.
            obs_cell = observed_cell.getcol(col).toarray().ravel()
            exp_cell = expected_cell.getcol(col).toarray().ravel()
            examples = zip(pair.cells, obs_cell, exp_cell, ratio(obs_cell, exp_cell))
            yield row, ([*triplet, table.cell_ids[cell], obs, exp, fold]
                        for cell, obs, exp, fold in examples)


def csv_row(values):
    return ["" if isinstance(value, (float, np.floating)) and not np.isfinite(value) else value
            for value in values]


def adjusted_p_values(pairs):
    return bh_adjust(np.concatenate([pair.p for pair in pairs])).reshape(len(pairs), -1) if pairs else []


def write_results(directory, table, pairs, alpha, *, report_all=False, significance="bh"):
    directory.mkdir(parents=True, exist_ok=True)
    keys = ["focal_type", "neighbor_type", "gene"]
    columns = [*keys, "eligible_cells", "observed", "expected", "enrichment", "p", "q", "permutation_z"]
    q = adjusted_p_values(pairs)
    if report_all:
        columns.extend(["null_mean", "null_variance", "cells_sampled_at_cap"])
        with (directory / "all_triplets.csv").open("w", newline="", encoding="utf-8") as all_triplets:
            writer = csv.writer(all_triplets)
            writer.writerow(columns)
            for pair, q_values in zip(pairs, q):
                folds = ratio(pair.observed, pair.expected)
                for index, name in enumerate(table.genes):
                    writer.writerow(csv_row([pair.focal, pair.neighbor, name, len(pair.cells), pair.observed[index],
                                             pair.expected[index], folds[index], pair.p[index], q_values[index],
                                             pair.z[index], pair.null_mean[index], pair.null_variance[index],
                                             pair.sampled_cells]))
    significant = 0
    with (directory / "significant_triplets.csv").open("w", newline="", encoding="utf-8") as triplets, \
         (directory / "significant_triplet_cells.csv").open("w", newline="", encoding="utf-8") as cells:
        triplet_writer, cell_writer = csv.writer(triplets), csv.writer(cells)
        triplet_writer.writerow(columns)
        cell_writer.writerow([*keys, "cell_id", "observed", "expected", "enrichment"])
        for row, cell_rows in triplet_rows(table, pairs, alpha, q=q, report_all=report_all,
                                          significance=significance):
            triplet_writer.writerow(csv_row(row))
            cell_writer.writerows(csv_row(cell_row) for cell_row in cell_rows)
            significant += 1
    return significant
