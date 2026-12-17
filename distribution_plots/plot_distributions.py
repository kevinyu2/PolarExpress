"""Plot Xenium transcript distributions across cell contacts."""

import argparse
import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, PercentFormatter
from shapely import intersects_xy, union_all

from contact_geometry import find_contacts, radial_bands, scores
from xenium import panel_genes, read_labels, read_masks, read_transcripts


def read_requests(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        if not {"label_a", "label_b", "gene"}.issubset(rows.fieldnames or []):
            raise ValueError(f"{path} needs label_a, label_b and gene columns.")
        requests = []
        for row in rows:
            a, b, gene = ((row[name] or "").strip() for name in ("label_a", "label_b", "gene"))
            if not all((a, b, gene)):
                raise ValueError(f"Missing label or gene at line {rows.line_num} of {path}.")
            requests.append((a, b, gene))
    if not requests:
        raise ValueError(f"No plot requests in {path}.")
    return requests


def scatter_dots(ax, x, values, upper, color, width, marker="o"):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not values.size:
        return
    # Spread observations horizontally by local density. Y values are unchanged.
    buckets = np.minimum((80 * values / upper).astype(int), 79)
    groups = np.argsort(buckets, kind="stable")
    offsets = np.zeros(values.size)
    for group in np.split(groups, np.flatnonzero(np.diff(buckets[groups])) + 1):
        if len(group) > 1:
            span = width * min(1, (len(group) - 1) / 10)
            offsets[group] = np.linspace(-span, span, len(group))
    ax.scatter(x + offsets, values, s=9, color=color, marker=marker,
               alpha=0.45, linewidths=0, rasterized=True)


def plot_request(path, request, series, rings):
    a, b, gene = request
    same_label = a == b
    upper = max(0.05, max((value for _, _, rows, baseline in series
                           for value in np.append(np.ravel(rows), baseline)
                           if np.isfinite(value)), default=0)) * 1.05
    fig, ax = plt.subplots(figsize=(10 if same_label else 15, 5.2), layout="constrained")
    colors = ("#225ea8", "#cb4b24")
    centers = np.arange(rings) + 0.5
    outside_position = rings + max(1.5, rings * 0.14)
    for index, (label, side, rows, baseline) in enumerate(series):
        positions = centers if same_label or side == 1 else -centers
        baseline_position = outside_position if same_label or side == 1 else -outside_position
        for position, values in zip(positions, np.asarray(rows).T):
            scatter_dots(ax, position, values, upper, colors[index], 0.35)
        scatter_dots(ax, baseline_position, baseline, upper, colors[index], 0.35, marker="D")
        ax.scatter([], [], color=colors[index], s=22,
                   label=f"{label} · contact sides ({len(rows)})")

    contact_position = rings if same_label else 0
    ax.axvline(contact_position, color="#6b7280", lw=1, zorder=0)
    if same_label:
        ticks = [0, rings / 2, rings, outside_position]
        tick_labels = ["Nuclear edge", "50%", "Contact", "Outside cones"]
        ax.set_xlim(-0.6, outside_position + 0.8)
    else:
        ticks = [-outside_position, -rings, -rings / 2, 0, rings / 2, rings, outside_position]
        tick_labels = ["Outside\ncones", "Nuclear\nedge", "50%", "Contact", "50%", "Nuclear\nedge", "Outside\ncones"]
        ax.set_xlim(-outside_position - 0.8, outside_position + 0.8)
    ax.set_xticks(ticks, tick_labels)
    ax.set_ylim(-upper * 0.015, upper)
    ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_ylabel("Gene frequency among transcripts")
    ax.set_title(f"{a} ↔ {b}   |   {gene}")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.05))
    if not any(rows for _, _, rows, _ in series):
        ax.text(0.5, 0.55, "No eligible contacts", ha="center", transform=ax.transAxes)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def points_in_region(coordinates, region, excluded):
    xy = np.asarray(coordinates).reshape(-1, 2)
    keep = intersects_xy(region, xy[:, 0], xy[:, 1])
    keep &= ~intersects_xy(excluded, xy[:, 0], xy[:, 1])
    return xy[keep]


def collect_scores(request, contacts, exclusions, labels, cells, nuclei, passing, transcripts, rings):
    a, b, gene = request
    series = {label: ([], []) for label in (a, b)}
    outside_regions = {}
    for contact in contacts:
        for side in contact:
            cell_id = side.cell_id
            label = labels[cell_id]
            partner = b if label == a else a
            key = cell_id, partner
            footprints = exclusions[key]
            cytoplasm = cells[cell_id].difference(nuclei[cell_id])
            if key not in outside_regions:
                outside_regions[key] = cytoplasm.difference(union_all(footprints))
            outside = outside_regions[key]
            if outside.area <= 1e-9 * cells[cell_id].area:
                continue
            competing = union_all([footprint for footprint in footprints if footprint is not side.footprint])
            focal = side.cone.difference(competing)
            if focal.area <= 1e-9 * cells[cell_id].area:
                continue
            eligible = outside.union(focal)
            excluded = nuclei[cell_id].union(competing)
            all_xy = points_in_region(passing.get(cell_id, ()), eligible, excluded)
            if not len(all_xy):
                continue
            coordinates = points_in_region(transcripts.get((cell_id, gene), ()), eligible, excluded)
            bands = [band.intersection(focal) for band in radial_bands(side, rings)]
            values = list(scores([*bands, outside], coordinates, all_xy))
            rows, baseline = series[label]
            rows.append(values[:-1])
            baseline.append(values[-1])
    return [(label, -1 if label == a and a != b else 1, rows, baseline)
            for label, (rows, baseline) in series.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xenium_folder", type=Path)
    parser.add_argument("requests", type=Path, help="CSV with label_a, label_b and gene")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--labels", type=Path, help="Custom CSV with cell_id and a label column")
    parser.add_argument("--label-column", default="cell_type", help="Column in the custom label CSV")
    parser.add_argument("--rings", type=int, default=10, help="Bands per cell side (default: 10)")
    parser.add_argument("--min-qv", type=float, default=20, help="Minimum transcript QV (default: 20)")
    parser.add_argument("--contact-distance", type=float, default=2,
                        help="Border proximity in micrometers (default: 2)")
    parser.add_argument("--split-distance", type=float, default=3,
                        help="Split a contact when the perimeter gap exceeds this many micrometers (default: 3)")
    args = parser.parse_args()
    if args.rings <= 0:
        parser.error("--rings must be positive")
    if not np.isfinite(args.min_qv):
        parser.error("--min-qv must be finite")
    if not (0 < args.contact_distance <= args.split_distance < np.inf):
        parser.error("require 0 < --contact-distance <= --split-distance, both finite")

    requests = read_requests(args.requests)
    labels, label_path = read_labels(args.xenium_folder, args.labels, args.label_column)
    print(f"Labels from {label_path}", flush=True)
    used_labels = {label for request in requests for label in request[:2]}
    absent = used_labels.difference(labels.values())
    if absent:
        raise ValueError(f"Unknown labels {sorted(absent)}. Available labels: {sorted(set(labels.values()))}")
    used_genes = {gene for _, _, gene in requests}
    features = args.xenium_folder / "cell_feature_matrix" / "features.tsv.gz"
    if features.is_file():
        absent = used_genes.difference(panel_genes(args.xenium_folder))
        if absent:
            raise ValueError(f"Requested genes absent from Xenium feature list: {sorted(absent)}")
    cell_ids = {cell_id for cell_id, label in labels.items() if label in used_labels}

    print("Reading nucleus and cell segmentation masks", flush=True)
    cells, nuclei = read_masks(args.xenium_folder, cell_ids)
    pairs = {frozenset(request[:2]) for request in requests}
    print(f"Finding contacts from {len(cells)} masks and {len(nuclei)} nuclei", flush=True)
    print(f"Border proximity {args.contact_distance:g} µm, split above {args.split_distance:g} µm", flush=True)
    contacts, exclusions = find_contacts(cells, nuclei, labels, pairs,
                                         distance=args.contact_distance, split_distance=args.split_distance)
    scored_ids = sorted({side.cell_id for pairs in contacts.values() for pair in pairs for side in pair})
    passing, transcripts = ({}, {})
    if scored_ids:
        print(f"Reading transcripts assigned to {len(scored_ids)} cells", flush=True)
        passing, transcripts = read_transcripts(args.xenium_folder, scored_ids, used_genes, args.min_qv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, request in enumerate(requests, start=1):
        paired_contacts = contacts[frozenset(request[:2])]
        series = collect_scores(request, paired_contacts, exclusions, labels, cells, nuclei, passing,
                                transcripts, args.rings)
        name = re.sub(r"[^a-zA-Z0-9_-]+", "_", "_".join(request)).strip("_")[:140]
        path = args.output_dir / f"{index:03d}_{name}.png"
        plot_request(path, request, series, args.rings)
        print(f"{path} ({len(paired_contacts)} paired contacts before cell exclusions)", flush=True)


if __name__ == "__main__":
    main()
