"""Read Xenium segmentation masks and transcript assignments."""

import csv
import gzip
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import zarr
from rasterio.features import shapes
from rasterio.transform import Affine
from shapely import make_valid, union_all
from shapely.affinity import affine_transform
from shapely.geometry import shape
from zarr.storage import ZipStore


def read_labels(folder, annotations=None, label_column="cell_type"):
    if annotations is None:
        clustering = folder / "analysis" / "clustering"
        candidates = sorted(clustering.glob("gene_expression_graphclust/clusters.csv"))
        if not candidates:
            candidates = sorted(clustering.glob("graphclust/clusters.csv"))
        if not candidates:
            raise ValueError("No Xenium graph-cluster CSV found. Supply --labels with cell labels.")
        annotations = candidates[0]
        id_column, label_column = "Barcode", "Cluster"
    else:
        id_column = "cell_id"

    with Path(annotations).open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        if not {id_column, label_column}.issubset(rows.fieldnames or []):
            raise ValueError(f"{annotations} needs columns {id_column!r} and {label_column!r}.")
        labels = {}
        for row in rows:
            cell_id, label = row[id_column].strip(), row[label_column].strip()
            if cell_id and label:
                if cell_id in labels and labels[cell_id] != label:
                    raise ValueError(f"Conflicting labels for {cell_id} in {annotations}.")
                labels[cell_id] = label
    return labels, annotations


def mask_shapes(mask, wanted, transform):
    """Polygonize mask pixels in chunks and reconnect shapes at chunk edges."""
    pieces = defaultdict(list)
    if not wanted:
        return {}
    chunk_y, chunk_x = mask.chunks
    wanted = np.asarray(sorted(wanted), dtype=np.uint32)
    for y in range(0, mask.shape[0], chunk_y):
        for x in range(0, mask.shape[1], chunk_x):
            tile = mask[y:y + chunk_y, x:x + chunk_x]
            include = np.isin(tile, wanted)
            if include.any():
                tile_transform = Affine.translation(x, y)
                for geometry, instance in shapes(tile.astype(np.int32), mask=include,
                                                 transform=tile_transform):
                    pieces[int(instance) & 0xFFFFFFFF].append(make_valid(shape(geometry)))
    # Join in integer pixel coordinates so floating-point rounding cannot split a seam.
    matrix = [transform.a, transform.b, transform.d, transform.e, transform.c, transform.f]
    return {instance: affine_transform(union_all(geometries), matrix)
            for instance, geometries in pieces.items()}


def cell_id_string(prefix, suffix):
    # Xenium encodes each hexadecimal digit of the prefix as a letter a–p.
    alphabet = str.maketrans("0123456789abcdef", "abcdefghijklmnop")
    return f"{int(prefix):08x}".translate(alphabet) + f"-{suffix}"


def physical_to_mask_transform(root):
    matrix = np.asarray(root["masks/homogeneous_transform"][:], dtype=float)
    if matrix.shape != (4, 4) or not np.allclose(matrix[3], [0, 0, 0, 1]):
        raise ValueError("Expected a 4×4 affine physical-to-pixel transform.")
    return Affine(matrix[0, 0], matrix[0, 1], matrix[0, 3],
                  matrix[1, 0], matrix[1, 1], matrix[1, 3])


def read_masks(folder, selected_ids, *, include_nuclei=True):
    with ZipStore(folder / "cells.zarr.zip", mode="r") as store:
        root = zarr.open_group(store=store, mode="r")
        cell_ids = [cell_id_string(prefix, suffix) for prefix, suffix in root["cell_id"][:]]
        selected = (range(len(cell_ids)) if selected_ids is None else
                    {i for i, cell_id in enumerate(cell_ids) if cell_id in selected_ids})
        if not selected:
            raise ValueError("No selected cell IDs match the Xenium mask archive.")

        transform = ~physical_to_mask_transform(root)
        cell_masks = mask_shapes(root["masks/1"], {i + 1 for i in selected}, transform)

        # Nuclear instance labels and cell indices can differ for multinucleated cells.
        owners, nucleus_masks = {}, {}
        if include_nuclei:
            nucleus_indices = root["polygon_sets/0/cell_index"][:]
            owners = {i + 1: int(owner) for i, owner in enumerate(nucleus_indices)
                      if owner in selected}
            nucleus_masks = mask_shapes(root["masks/0"], owners, transform)

    nuclei_by_cell = defaultdict(list)
    for instance, geometry in nucleus_masks.items():
        nuclei_by_cell[cell_ids[owners[instance]]].append(geometry)
    cells = {cell_ids[instance - 1]: geometry for instance, geometry in cell_masks.items()}
    nuclei = {cell_id: union_all(geometries) for cell_id, geometries in nuclei_by_cell.items()}
    return cells, nuclei


def panel_genes(folder):
    features = folder / "cell_feature_matrix" / "features.tsv.gz"
    with gzip.open(features, "rt", encoding="utf-8", newline="") as file:
        return [name for _, name, feature_type in csv.reader(file, delimiter="\t")
                if feature_type == "Gene Expression"]


def read_transcripts(folder, cell_ids, genes, min_qv):
    """Retain XY positions for the denominator and index the requested genes."""
    passing = defaultdict(list)
    coordinates = defaultdict(list)
    parquet = pq.ParquetFile(folder / "transcripts.parquet")
    cell_values = pa.array(cell_ids)
    gene_values = None if "is_gene" in parquet.schema_arrow.names else pa.array(panel_genes(folder))
    requested = pa.array(sorted(genes))
    columns = ["cell_id", "feature_name", "x_location", "y_location", "qv"]
    if gene_values is None:
        columns.append("is_gene")

    for batch in parquet.iter_batches(columns=columns):
        cell_index = pc.index_in(pc.cast(batch["cell_id"], pa.string()), value_set=cell_values)
        features = pc.cast(batch["feature_name"], pa.string())
        is_gene = batch["is_gene"] if gene_values is None else pc.is_in(features, value_set=gene_values)
        keep = pc.and_(pc.is_valid(cell_index), is_gene)
        keep = pc.and_(keep, pc.greater_equal(batch["qv"], min_qv))
        indices = pc.filter(cell_index, keep).to_numpy()
        subset = batch.filter(keep)
        points = np.column_stack([subset["x_location"].to_numpy(), subset["y_location"].to_numpy()])
        if indices.size:
            order = np.argsort(indices, kind="stable")
            for group in np.split(order, np.flatnonzero(np.diff(indices[order])) + 1):
                passing[cell_ids[indices[group[0]]]].append(points[group])

        keep = pc.and_(keep, pc.is_in(features, value_set=requested))
        subset = batch.filter(keep)
        indices = pc.filter(cell_index, keep).to_numpy()
        xy = zip(subset["x_location"].to_numpy(), subset["y_location"].to_numpy())
        for index, gene, point in zip(indices, subset["feature_name"].to_pylist(), xy):
            coordinates[cell_ids[index], gene].append(point)
    return {cell_id: np.concatenate(groups) for cell_id, groups in passing.items()}, coordinates
