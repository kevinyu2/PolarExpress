"""Render model boundary sections and optionally export Explorer annotations."""

import argparse
import json
import sys
from pathlib import Path
from uuid import uuid4

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import zarr
from matplotlib.colors import BoundaryNorm, ListedColormap, to_hex
from matplotlib.lines import Line2D
from rasterio.features import shapes
from rasterio.transform import Affine
from shapely import constrained_delaunay_triangles, intersects_xy, make_valid
from shapely.affinity import affine_transform
from shapely.geometry import mapping, shape
from shapely.strtree import STRtree
from zarr.storage import ZipStore

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "distribution_plots"))

from boundaries import cell_regions, nearest_regions
from contact_geometry import iter_parts
from xenium import physical_to_mask_transform, read_labels, read_masks


def section_grid(cell, entries):
    """Sample the same nearest-section rule at display pixel centers in µm."""
    xmin, ymin, xmax, ymax = cell.bounds
    width, height = xmax - xmin, ymax - ymin
    nx = min(1024, max(1, int(np.ceil(width / .2))))
    ny = min(1024, max(1, int(np.ceil(height / .2))))
    dx, dy = width / nx, height / ny
    x, y = np.meshgrid(xmin + (np.arange(nx) + .5) * dx, ymin + (np.arange(ny) + .5) * dy)
    inside = intersects_xy(cell, x, y)
    grid = np.zeros((ny, nx), dtype=np.int32)
    if inside.any():
        tree = STRtree([geometry for geometry, _ in entries])
        regions, _ = nearest_regions(tree, np.column_stack((x[inside], y[inside])))
        grid[inside] = regions + 1
    return grid, Affine(dx, 0, xmin, 0, dy, ymin)


def plot_lines(ax, geometry, **style):
    kind = "LineString" if geometry.geom_type != "LinearRing" else "LinearRing"
    for line in iter_parts(geometry, kind):
        xy = np.asarray(line.coords)
        ax.plot(xy[:, 0], xy[:, 1], **style)


def region_names(entries, labels):
    return [f"{index}  Open" if neighbor is None else f"{index}  {labels.get(neighbor, 'unassigned')} · {neighbor}"
            for index, (_, neighbor) in enumerate(entries, 1)]


def render(path, cell_id, cells, entries, names, colors, grid):
    cell = cells[cell_id]
    xmin, ymin, xmax, ymax = cell.bounds
    fig, ax = plt.subplots(figsize=(9, max(5, min(12, .28 * len(entries) + 2))), layout="constrained")
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(len(entries) + 1) + .5, cmap.N)
    ax.imshow(np.ma.masked_equal(grid, 0), extent=(xmin, xmax, ymax, ymin), origin="upper",
              cmap=cmap, norm=norm, interpolation="nearest", alpha=.27, zorder=0)

    for neighbor in sorted({neighbor for _, neighbor in entries if neighbor is not None}):
        plot_lines(ax, cells[neighbor].boundary, color="#77828f", lw=1, zorder=1)
    plot_lines(ax, cell.boundary, color="#1f2530", lw=1, zorder=2)
    legend = []
    for (line, neighbor), name, color in zip(entries, names, colors):
        style = "--" if neighbor is None else "-"
        plot_lines(ax, line, color=color, lw=2.6, ls=style, zorder=3)
        legend.append(Line2D([0], [0], color=color, lw=2.6, ls=style,
                             label=f"{name}  ({line.length:.1f} µm)"))
    if legend:
        legend.append(Line2D([0], [0], color="#77828f", lw=1, label="Neighbor mask"))
        ax.legend(handles=legend, loc="center left", bbox_to_anchor=(1.02, .5), frameon=False)
    ax.set(xlim=(xmin - 4, xmax + 4), ylim=(ymax + 4, ymin - 4), aspect="equal",
           xlabel="X (µm)", ylabel="Y (µm)", title=f"Boundary sections · {cell_id}")
    fig.savefig(path, dpi=190)
    plt.close(fig)


def export_explorer(path, cell_id, cell, names, colors, grid, transform, pixel_transform):
    features = []
    matrix = [pixel_transform.a, pixel_transform.b, pixel_transform.d, pixel_transform.e,
              pixel_transform.c, pixel_transform.f]
    for outline, value in shapes(grid, mask=grid > 0, transform=transform):
        index = int(value) - 1
        clipped = make_valid(shape(outline)).intersection(cell)
        for area in iter_parts(clipped, "Polygon"):
            pieces = (constrained_delaunay_triangles(area).geoms
                      if area.interiors or len(area.exterior.coords) >= 100_000 else [area])
            for piece in pieces:
                outline_px = affine_transform(piece, matrix)
                color = bytes.fromhex(to_hex(colors[index])[1:])
                label = f"{cell_id} · {names[index]}"
                features.append({"type": "Feature", "id": str(uuid4()), "geometry": mapping(outline_px),
                                 "properties": {"objectType": "annotation", "name": label,
                                                "classification": {"name": label, "color": list(color)}}})
    if not features:
        raise ValueError(f"No display-grid polygons for {cell_id}")
    if len(features) >= 10_000:
        raise ValueError(f"{cell_id} exceeds the Explorer limit of 10,000 polygons")
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xenium_folder", type=Path)
    parser.add_argument("--cell-id", action="append", required=True, help="Xenium barcode. Repeat for more cells.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--labels", type=Path, help="Optional cell annotation CSV")
    parser.add_argument("--label-column", default="cell_type")
    parser.add_argument("--explorer", action="store_true", help="Also write polygon GeoJSON for Xenium Explorer v4.1+")
    args = parser.parse_args()

    if args.labels is not None or any((args.xenium_folder / "analysis" / "clustering" / method / "clusters.csv").is_file()
                                      for method in ("gene_expression_graphclust", "graphclust")):
        labels, _ = read_labels(args.xenium_folder, args.labels, args.label_column)
    else:
        labels = {}
    print("Reading Xenium masks to identify all potential neighbors", flush=True)
    cells, _ = read_masks(args.xenium_folder, None, include_nuclei=False)
    selected = set(args.cell_id)
    missing = selected - cells.keys()
    if missing:
        parser.error(f"Cell IDs absent from this Xenium region: {', '.join(sorted(missing))}")

    pixel_transform = None
    if args.explorer:
        with ZipStore(args.xenium_folder / "cells.zarr.zip", mode="r") as store:
            pixel_transform = physical_to_mask_transform(zarr.open_group(store=store, mode="r"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for cell_id, entries in cell_regions(cells, selected):
        names = region_names(entries, labels)
        palette = plt.get_cmap("tab20" if len(entries) <= 20 else "turbo", len(entries))
        colors = [palette(i) for i in range(len(entries))]
        grid, transform = section_grid(cells[cell_id], entries)
        path = args.output_dir / f"{cell_id}.png"
        render(path, cell_id, cells, entries, names, colors, grid)
        print(path, flush=True)
        if pixel_transform is not None:
            overlay = path.with_suffix(".geojson")
            export_explorer(overlay, cell_id, cells[cell_id], names, colors, grid, transform, pixel_transform)
            print(overlay, flush=True)


if __name__ == "__main__":
    main()
