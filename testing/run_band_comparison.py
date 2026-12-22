"""Compare the overlapping-band nulls at 3 µm on synthetic data."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import sparse
from shapely.ops import nearest_points

# Import the fixture helper first so its model imports are available.
from run_synthetic import GENES, synthetic_slice, write_model_files
from write_synthetic_xenium import write_viewer_files

from band_test import test_band_pairs
from boundaries import cell_regions
from counts import count_transcripts
from permutation import bh_adjust
from xenium import read_labels, read_masks


MARKER = "OverlapMarker"
MARKER_COPIES = 12
OUTPUT = Path(__file__).resolve().parent / "bands"


def synthetic_band_slice():
    cells, labels, transcripts, _, _ = synthetic_slice()
    # Every regular A cell gets a marker at a junction between its B and open
    # arcs. These copies belong to both bands at a width of 3 µm.
    focal_ids = {cell_id for cell_id, label in labels.items() if label == "A"}
    rng = np.random.default_rng(17)
    for cell_id, regions in cell_regions(cells, focal_ids):
        contact, = [arc for arc, neighbor in regions if labels.get(neighbor) == "B"]
        open_arcs = [arc for arc, neighbor in regions if neighbor is None]
        contact_end, open_end = nearest_points(contact, min(open_arcs, key=contact.distance))
        assert contact_end.distance(open_end) < 1e-8
        edge = np.asarray(contact_end.coords[0])
        inward = np.asarray(cells[cell_id].centroid.coords[0]) - edge
        position = edge + .7 * inward / np.linalg.norm(inward)
        for x, y in position + rng.uniform(-.1, .1, size=(MARKER_COPIES, 2)):
            transcripts.append((cell_id, MARKER, x, y))
    return cells, labels, transcripts


def check_overlap_atoms(table):
    gene = table.genes.index(MARKER)
    rows = table.counts[:, gene].tocoo()
    assert rows.data.sum() == 36 * MARKER_COPIES
    for row in rows.row:
        labels = table.segment_types[table.atom_cells[row]]
        bits = np.unpackbits(np.frombuffer(table.masks[row], dtype=np.uint8), count=len(labels))
        assert {label for label, bit in zip(labels, bits) if bit} == {"B", "open"}


def compare(table, width_um, permutations, path):
    options = dict(permutations=permutations, seed=0, cap=2000, workers=1, backend=(np, sparse.csr_matrix))
    analytic = list(test_band_pairs(table, no_simulation=True, **options))
    empirical = list(test_band_pairs(table, no_simulation=False, **options))
    assert [(p.focal, p.neighbor) for p in analytic] == [(p.focal, p.neighbor) for p in empirical]
    aq = bh_adjust(np.concatenate([p.p for p in analytic])).reshape(len(analytic), -1)
    eq = bh_adjust(np.concatenate([p.p for p in empirical])).reshape(len(empirical), -1)

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["band_width_um", "focal_type", "neighbor_type", "gene", "eligible_cells", "observed",
                         "expected", "enrichment", "analytic_null_mean", "analytic_null_variance", "analytic_z",
                         "analytic_p", "analytic_q", "cells_sampled_at_cap", "permutation_null_mean",
                         "permutation_null_variance", "permutation_z", "permutation_p", "permutation_q", "permutations"])
        for a, e, a_q, e_q in zip(analytic, empirical, aq, eq):
            np.testing.assert_array_equal(a.observed, e.observed)
            np.testing.assert_allclose(a.expected, e.expected)
            for i, gene in enumerate(table.genes):
                observed, expected = a.observed[i], a.expected[i]
                row = [width_um, a.focal, a.neighbor, gene, len(a.cells), observed, expected,
                       observed / expected if expected > 0 else np.nan, a.null_mean[i], a.null_variance[i],
                       a.z[i], a.p[i], a_q[i], a.sampled_cells, e.null_mean[i], e.null_variance[i],
                       e.z[i], e.p[i], e_q[i], permutations]
                writer.writerow(["" if isinstance(v, (np.floating, float)) and np.isnan(v) else v for v in row])

    a = next(p for p in analytic if (p.focal, p.neighbor) == ("A", "B"))
    e = next(p for p in empirical if (p.focal, p.neighbor) == ("A", "B"))
    gene = table.genes.index(MARKER)
    # B or its adjacent open section picks up the marker. The other two
    # equally likely labels pick up no marker. Each label gets 48 other spots.
    high = MARKER_COPIES - MARKER_COPIES * (48 + MARKER_COPIES) / (4 * 48 + MARKER_COPIES)
    low = -MARKER_COPIES * 48 / (4 * 48 + MARKER_COPIES)
    np.testing.assert_allclose(a.observed[gene], 36 * MARKER_COPIES)
    np.testing.assert_allclose(a.null_mean[gene], 36 * (high + low) / 2)
    np.testing.assert_allclose(a.null_variance[gene], 36 * ((high - low) / 2) ** 2)
    np.testing.assert_allclose(a.z[gene], 6)
    if permutations >= 1000:
        np.testing.assert_allclose(e.null_variance[gene], a.null_variance[gene], rtol=.15)
        np.testing.assert_allclose(e.z[gene], a.z[gene], atol=.5)
    print(f"{width_um:g} um: {len(analytic) * len(table.genes)} triplets; {len(table.masks)} atoms; "
          f"{MARKER} z={a.z[gene]:.3f}/{e.z[gene]:.3f}, p={a.p[gene]:.4g}/{e.p[gene]:.4g}", flush=True)
    print(f"Wrote {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--permutations", type=int, default=1000)
    args = parser.parse_args()
    if args.permutations < 2:
        parser.error("--permutations must be at least 2")

    folder = OUTPUT / "synthetic_xenium"
    cells, labels, transcripts = synthetic_band_slice()
    write_model_files(folder, labels, transcripts)
    write_viewer_files(folder, cells, labels, transcripts, [*GENES, MARKER])
    loaded_labels, _ = read_labels(folder)
    loaded_cells, _ = read_masks(folder, None, include_nuclei=False)
    width_um = 3.0
    table = count_transcripts(folder, loaded_cells, loaded_labels, 0, 20, band_width=width_um)
    check_overlap_atoms(table)
    compare(table, width_um, args.permutations, OUTPUT / "all_triplets_3um.csv")


if __name__ == "__main__":
    main()
