"""Generate a small Xenium-like fixture and compare both nearest-boundary nulls."""

import argparse
import csv
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from shapely.geometry import box

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(REPO / "models" / "simple_permutation"), str(REPO / "distribution_plots")]

from boundaries import cell_regions
from contact_geometry import iter_parts
from counts import count_transcripts
from permutation import bh_adjust, test_pairs
from xenium import cell_id_string, read_labels, read_masks

from write_synthetic_xenium import write_viewer_files


COLORS = {"TowardB": "#2563eb", "TowardC": "#c02669", "BalancedClump": "#cf7411",
          "SingleClump": "#008563", "Uniform": "#64748b", "Background": "#c3ccd7"}
GENES = list(COLORS)


def synthetic_slice():
    rng = np.random.default_rng(6)
    shapes, types, transcripts = {}, {}, []

    def add_cell(cell_type, bounds):
        cell_id = cell_id_string(len(shapes) + 1, 1)
        shapes[cell_id] = box(*bounds)
        types[cell_id] = cell_type
        return cell_id

    def add_spots(cell_id, x, y, counts):
        for gene, count in counts.items():
            for dx, dy in rng.uniform(-.30, .30, size=(count, 2)):
                transcripts.append((cell_id, gene, x + dx, y + dy))

    for index in range(36):
        x, y = 12 + 39 * (index % 6), 10 + 24 * (index // 6)
        focal = add_cell("A", (x, y, x + 12, y + 12))
        add_cell("B", (x - 5, y, x, y + 12))
        add_cell("C", (x + 12, y, x + 17, y + 12))
        sites = [(x + 1, y + 6), (x + 6, y + 1), (x + 11, y + 6), (x + 6, y + 11)]
        for side, (sx, sy) in enumerate(sites):
            counts = {"TowardB": 16 if side == 0 else 2,
                      "TowardC": 16 if side == 2 else 2,
                      "BalancedClump": 10 if side == index % 4 else 0,
                      "Uniform": 3}
            counts["Background"] = 48 - sum(counts.values())
            add_spots(focal, sx, sy, counts)

    # A separate focal cell has many candidate sections but just one B contact.
    x, y, width, height = 260, 15, 56, 42
    lone = add_cell("SingleA", (x, y, x + width, y + height))
    for i, left in enumerate(range(x + 5, x + width - 3, 11)):
        add_cell("B" if i == 2 else "C", (left, y - 4, left + 3, y))
        add_cell("C", (left, y + height, left + 3, y + height + 4))
    for top in range(y + 6, y + height - 3, 11):
        add_cell("C", (x - 4, top, x, top + 3))
        add_cell("C", (x + width, top, x + width + 4, top + 3))

    regions = dict(cell_regions(shapes, {lone}))[lone]
    origin = np.asarray(shapes[lone].centroid.coords[0])
    for arc, neighbor in regions:
        line = max(iter_parts(arc, "LineString"), key=lambda part: part.length)
        p = np.asarray(line.interpolate(.5, normalized=True).coords[0])
        vector = origin - p
        sx, sy = p + .8 * vector / np.linalg.norm(vector)
        copies = 22 if types.get(neighbor) == "B" else 0
        add_spots(lone, sx, sy, {"SingleClump": copies, "Uniform": 3, "Background": 45 - copies})

    for cell_id, cell_type in types.items():
        if cell_type not in {"B", "C"}:
            continue
        x0, y0, x1, y1 = shapes[cell_id].bounds
        mid_x, mid_y = (x0 + x1) / 2, (y0 + y1) / 2
        add_spots(cell_id, mid_x, mid_y, {"Background": 24})
    return shapes, types, transcripts, lone, len(regions)


def write_model_files(folder, types, transcripts):
    clusters = folder / "analysis" / "clustering" / "gene_expression_graphclust"
    clusters.mkdir(parents=True, exist_ok=True)
    with (clusters / "clusters.csv").open("w", newline="", encoding="utf-8") as file:
        rows = csv.writer(file)
        rows.writerow(["Barcode", "Cluster"])
        rows.writerows(types.items())
    cell_ids, genes, x, y = zip(*transcripts)
    pq.write_table(pa.table(dict(cell_id=cell_ids, feature_name=genes, x_location=x, y_location=y,
                                 qv=np.full(len(genes), 30, dtype=np.float32), is_gene=np.ones(len(genes), dtype=bool))),
                   folder / "transcripts.parquet")


def compare(folder, output, permutations, rare_sections):
    labels, _ = read_labels(folder)
    masks, _ = read_masks(folder, None, include_nuclei=False)
    table = count_transcripts(folder, masks, labels, 0, 20)
    analytic = list(test_pairs(table, permutations, 0, "cpu", no_simulation=True))
    empirical = list(test_pairs(table, permutations, 0, "cpu"))
    assert [(p.focal, p.neighbor) for p in analytic] == [(p.focal, p.neighbor) for p in empirical]
    q_analytic = bh_adjust(np.concatenate([p.p for p in analytic])).reshape(len(analytic), -1)
    q_empirical = bh_adjust(np.concatenate([p.p for p in empirical])).reshape(len(empirical), -1)
    featured = {}
    with output.open("w", newline="", encoding="utf-8") as file:
        rows = csv.writer(file)
        rows.writerow(["focal_type", "neighbor_type", "gene", "eligible_cells", "observed", "expected", "enrichment",
                       "analytic_z", "analytic_p", "analytic_q", "permutation_z", "permutation_p", "permutation_q",
                       "permutations", "permutation_p_floor"])
        for ap, ep, aq, eq in zip(analytic, empirical, q_analytic, q_empirical):
            np.testing.assert_array_equal(ap.observed, ep.observed)
            np.testing.assert_allclose(ap.expected, ep.expected)
            for i, gene in enumerate(table.genes):
                observed, expected = ap.observed[i], ap.expected[i]
                row = [ap.focal, ap.neighbor, gene, len(ap.cells), observed, expected,
                       observed / expected if expected else np.nan, ap.z[i], ap.p[i], aq[i], ep.z[i], ep.p[i], eq[i],
                       permutations, 1 / (permutations + 1)]
                rows.writerow(["" if isinstance(v, (np.floating, float)) and np.isnan(v) else v for v in row])
                featured[ap.focal, ap.neighbor, gene] = row

    hit = featured["A", "B", "TowardB"]
    assert hit[3] == 36 and hit[4] == 576
    np.testing.assert_allclose(hit[5:7], [198, 32/11])
    null = featured["A", "B", "BalancedClump"]
    np.testing.assert_allclose(null[4:6], [90, 90])
    assert null[8] == null[11] == 1
    clump = featured["SingleA", "B", "SingleClump"]
    np.testing.assert_allclose(clump[7], np.sqrt(rare_sections - 1))
    print(f"Planted A -> B, TowardB: z = {hit[7]:.3f} / {hit[10]:.3f}; p = {hit[8]:.4g} / {hit[11]:.4g}")
    print(f"Single-cell clump: exact discrete p = 1/{rare_sections}; analytic p = {clump[8]:.4g}; "
          f"simulated p = {clump[11]:.4g}")
    print(f"Wrote {len(featured)} triplets to {output}")


def preview(path, cells, labels, transcripts, lone):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), layout="constrained")
    for ax, cell_id, title in zip(axes, (next(iter(cells)), lone), ("One of 36 polarized A cells", "Single-cell clump control")):
        xmin, ymin, xmax, ymax = cells[cell_id].bounds
        pad = 5
        viewport = box(xmin - pad, ymin - pad, xmax + pad, ymax + pad)
        for other, geom in cells.items():
            if geom.intersects(viewport):
                x0, y0, x1, y1 = geom.bounds
                is_focal = other == cell_id
                fill = {"B": "#dceaff", "C": "#fde0ef"}.get(labels[other], "#f8fafc")
                ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=fill,
                                       edgecolor="#243444", lw=1.3 if is_focal else .75))
                if not is_focal:
                    cx = np.clip(geom.centroid.x, xmin - pad + .7, xmax + pad - .7)
                    cy = np.clip(geom.centroid.y, ymin - pad + .7, ymax + pad - .7)
                    ax.text(cx, cy, labels[other], ha="center", va="center", fontsize=8)
        for gene in GENES:
            xy = np.array([(x, y) for cell, name, x, y in transcripts if cell == cell_id and name == gene])
            if xy.size:
                ax.scatter(*xy.T, s=10, color=COLORS[gene], alpha=.75, linewidths=0,
                           zorder=3 if gene != "Background" else 2)
        ax.set(xlim=(xmin - pad, xmax + pad), ylim=(ymax + pad, ymin - pad), aspect="equal",
               xlabel="X (µm)", ylabel="Y (µm)", title=title)
    handles = [Line2D([], [], color=COLORS[g], marker="o", ls="", label=g) for g in GENES]
    fig.legend(handles=handles, ncol=6, loc="lower center", bbox_to_anchor=(.5, -.05), frameon=False)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--permutations", type=int, default=1000)
    args = parser.parse_args()
    if args.permutations < 2:
        parser.error("--permutations must be at least 2")
    folder = HERE / "synthetic_xenium"
    cells, types, transcripts, lone, rare_sections = synthetic_slice()
    write_model_files(folder, types, transcripts)
    write_viewer_files(folder, cells, types, transcripts, GENES)
    compare(folder, HERE / "all_triplets.csv", args.permutations, rare_sections)
    preview(HERE / "preview.png", cells, types, transcripts, lone)


if __name__ == "__main__":
    main()
