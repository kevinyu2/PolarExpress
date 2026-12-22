"""Band membership and reusable sparse atom counts."""

import json
import os
import tempfile
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from shapely import distance, points


@dataclass(frozen=True)
class BandTable:
    cell_ids: list[str]
    cell_types: list[str]
    segment_types: list[list[str | None]]
    atom_cells: np.ndarray
    masks: list[bytes]
    genes: list[str]
    counts: sparse.csr_matrix


def band_memberships(index, xy, width, exclusion):
    xy_points = points(xy)
    transcript, segment = index.query(xy_points, predicate="dwithin", distance=width)
    if not transcript.size:
        return transcript, [], transcript
    included = np.unique(transcript)
    belongs = np.zeros((len(xy), len(index.geometries)), dtype=bool)
    belongs[transcript, segment] = True
    if exclusion > 0:
        depth = np.full(len(xy), np.inf)
        np.minimum.at(depth, transcript, distance(xy_points[transcript], index.geometries[segment]))
        included = included[depth[included] >= exclusion]
    packed = np.packbits(belongs[included], axis=1)
    masks, inverse = np.unique(packed, axis=0, return_inverse=True)
    return included, [row.tobytes() for row in masks], inverse.reshape(-1)


def cache_identity(folder, labels_path, label_column, width_um, exclusion, min_qv):
    files = {}
    for path in (folder / "cells.zarr.zip", folder / "transcripts.parquet",
                 folder / "cell_feature_matrix" / "features.tsv.gz", labels_path):
        try:
            stat = path.stat()
            files[str(path.resolve())] = [stat.st_size, stat.st_mtime_ns]
        except FileNotFoundError:
            files[str(path.resolve())] = None
    return dict(version=1, files=files, label_column=label_column, width_um=width_um,
                exclusion=exclusion, min_qv=min_qv)


def save_cache(path, table, identity):
    metadata = json.dumps(dict(identity=identity, cell_ids=table.cell_ids, cell_types=table.cell_types,
                               segment_types=table.segment_types, genes=table.genes))
    offsets = np.r_[0, np.cumsum([len(mask) for mask in table.masks], dtype=np.int64)]
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary_path = stream.name
        try:
            np.savez_compressed(stream, metadata=metadata, atom_cells=table.atom_cells, mask_offsets=offsets,
                                masks=np.frombuffer(b"".join(table.masks), dtype=np.uint8),
                                data=table.counts.data, indices=table.counts.indices, indptr=table.counts.indptr)
        except BaseException:
            stream.close()
            os.unlink(temporary_path)
            raise
    try:
        os.replace(temporary_path, path)
    except OSError:
        os.unlink(temporary_path)
        raise


def read_cache(path, identity):
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(archive["metadata"].item())
        stored_identity = meta["identity"]
        if "width_nm" in stored_identity:
            # Convert metadata from caches written before the CLI switched units.
            stored_identity["width_um"] = stored_identity.pop("width_nm") / 1000
        if stored_identity != identity:
            raise ValueError(f"Band cache {path} does not match the input files or settings. Choose a new cache path.")
        owners = archive["atom_cells"]
        mask_bytes = archive["masks"].tobytes()
        offsets = archive["mask_offsets"]
        masks = [mask_bytes[start:stop] for start, stop in zip(offsets, offsets[1:])]
        counts = sparse.csr_matrix((archive["data"], archive["indices"], archive["indptr"]),
                                   shape=(len(owners), len(meta["genes"])))
    return BandTable(meta["cell_ids"], meta["cell_types"], meta["segment_types"], owners,
                     masks, meta["genes"], counts)
