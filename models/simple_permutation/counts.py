"""Stream Xenium transcripts into a sparse boundary-region count table."""

from time import monotonic

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy import sparse
from shapely import intersects_xy
from shapely.strtree import STRtree

from band_table import BandTable, band_memberships
from boundaries import cell_regions, nearest_regions
from parallel import batches, ordered_map, worker_pool
from permutation import CountTable, Region
from xenium import panel_genes


def count_transcripts(folder, cells, labels, boundary_exclusion, min_qv, *, workers=1, band_width=None):
    if "open" in labels.values():
        raise ValueError("The label 'open' is reserved for stretches without a neighbor.")
    cell_ids = sorted(cells.keys() & labels.keys())
    if not cell_ids:
        raise ValueError("No labeled cells match the Xenium masks.")
    cell_types = [labels[cell_id] for cell_id in cell_ids]
    regions, indexes, offsets, segment_types = [], [], [], []
    atom_cells, masks, atom_ids = [], [], {}
    print(f"Building boundary regions for {len(cell_ids):,} labeled cells with {workers} workers", flush=True)
    started = last_update = monotonic()
    for cell_idx, (_, entries) in enumerate(cell_regions(cells, set(cell_ids), workers)):
        indexes.append(STRtree([geometry for geometry, _ in entries]))
        types = ["open" if owner is None else labels.get(owner) for _, owner in entries]
        if band_width is None:
            offsets.append(len(regions))
            regions.extend(Region(cell_idx, label) for label in types)
        else:
            segment_types.append(types)
        if monotonic() - last_update >= 30:
            print(f"Boundaries: {cell_idx + 1:,}/{len(cell_ids):,} cells", flush=True)
            last_update = monotonic()
    segment_count = len(regions) if band_width is None else sum(map(len, segment_types))
    print(f"Built {segment_count:,} boundary segments in {monotonic() - started:.1f}s", flush=True)

    parquet = pq.ParquetFile(folder / "transcripts.parquet")
    cell_values = pa.array(cell_ids, type=pa.string())
    feature_file = folder / "cell_feature_matrix" / "features.tsv.gz"
    have_gene_flag = "is_gene" in parquet.schema_arrow.names
    if feature_file.is_file():
        genes = list(dict.fromkeys(panel_genes(folder)))
    elif have_gene_flag:
        genes = []
    else:
        raise ValueError("Need is_gene in transcripts.parquet or the Xenium gene feature list.")
    gene_codes = {gene: i for i, gene in enumerate(genes)}
    gene_values = pa.array(genes, type=pa.string())
    columns = ["cell_id", "feature_name", "x_location", "y_location", "qv"]
    if have_gene_flag:
        columns.append("is_gene")

    rows, cols, values = [], [], []
    assignment_description = "nearest boundary region" if band_width is None else "overlapping boundary bands"
    print(f"Counting gene transcripts by {assignment_description}", flush=True)
    last_update = monotonic()
    read = 0
    with worker_pool(workers) as executor:
        for batch in parquet.iter_batches(columns=columns, batch_size=262_144, use_threads=False):
            read += len(batch)
            if monotonic() - last_update >= 30:
                print(f"Transcript rows scanned: {read:,}/{parquet.metadata.num_rows:,}", flush=True)
                last_update = monotonic()
            identifiers = pc.index_in(pc.cast(batch["cell_id"], pa.string()), value_set=cell_values)
            features = pc.cast(batch["feature_name"], pa.string())
            is_gene = batch["is_gene"] if have_gene_flag else pc.is_in(features, value_set=gene_values)
            keep = pc.and_(pc.and_(pc.is_valid(identifiers), is_gene), pc.greater_equal(batch["qv"], min_qv))
            subset = batch.filter(keep)
            ids = pc.filter(identifiers, keep).to_numpy()
            if not ids.size:
                continue
            names = pc.dictionary_encode(pc.filter(features, keep))
            codes = np.asarray([gene_codes.setdefault(name, len(gene_codes)) for name in names.dictionary.to_pylist()])
            gene = codes[names.indices.to_numpy()]
            xy = np.column_stack([subset["x_location"].to_numpy(), subset["y_location"].to_numpy()])
            order = np.argsort(ids, kind="stable")
            assigned = np.full(len(ids), -1, dtype=np.int64)

            def assignments(groups):
                bands = []
                for group in groups:
                    cell = ids[group[0]]
                    inside = intersects_xy(cells[cell_ids[cell]], xy[group, 0], xy[group, 1])
                    group = group[inside]
                    if not group.size:
                        continue
                    if band_width is None:
                        nearest, depth = nearest_regions(indexes[cell], xy[group])
                        retain = depth >= boundary_exclusion
                        assigned[group[retain]] = offsets[cell] + nearest[retain]
                    else:
                        retain, local_masks, inverse = band_memberships(indexes[cell], xy[group],
                                                                        band_width, boundary_exclusion)
                        if retain.size:
                            bands.append((cell, group[retain], local_masks, inverse))
                return bands

            groups = np.split(order, np.flatnonzero(np.diff(ids[order])) + 1)
            for band_batch in ordered_map(assignments, batches(groups, 32), executor, workers):
                for cell, transcripts, local_masks, inverse in band_batch:
                    ids_by_mask = []
                    for mask in local_masks:
                        key = (cell, mask)
                        index = atom_ids.get(key)
                        if index is None:
                            index = atom_ids[key] = len(masks)
                            masks.append(mask)
                            atom_cells.append(cell)
                        ids_by_mask.append(index)
                    assigned[transcripts] = np.asarray(ids_by_mask)[inverse]
            keep = assigned >= 0
            pairs, counts = np.unique(np.column_stack([assigned[keep], gene[keep]]), axis=0, return_counts=True)
            rows.append(pairs[:, 0])
            cols.append(pairs[:, 1])
            values.append(counts)

    shape = (len(regions) if band_width is None else len(masks), len(gene_codes))
    matrix = sparse.csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape=shape) \
        if values else sparse.csr_matrix(shape, dtype=np.int64)
    if band_width is None:
        return CountTable(cell_ids, cell_types, regions, list(gene_codes), matrix)
    return BandTable(cell_ids, cell_types, segment_types, np.asarray(atom_cells, dtype=np.int64),
                     masks, list(gene_codes), matrix)
