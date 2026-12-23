"""Export simulated Parquet points and Xenium segmentation for Xenium Explorer.

From the repository root, with NumPy, PyArrow, SciPy, tifffile and Zarr 3:
python simulation/export_xenium.py testing/synthetic_xenium testing/simulation/transcripts.parquet testing/simulation/explorer
"""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import tempfile
import uuid

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse
import tifffile
import zarr
from zarr.storage import ZipStore

@contextmanager
def archive(path, **attributes):
    with ZipStore(path, mode="w") as store:
        yield zarr.open_group(store=store, mode="w", zarr_format=2, attributes=attributes)


def blank_image(path, shape, pixel):
    # Explorer requires a morphology image. Stream black tiles even for large slides.
    tile = np.zeros((256, 256), dtype=np.uint16)
    levels = [shape]
    while max(levels[-1]) > 512 and min(levels[-1]) > 1:
        levels.append(tuple((n + 1) // 2 for n in levels[-1]))
    with tifffile.TiffWriter(path, ome=True, bigtiff=np.prod(shape) >= 2**30) as image:
        for i, (height, width) in enumerate(levels):
            count = ((height + 255) // 256) * ((width + 255) // 256)
            options = dict(subfiletype=1) if i else dict(
                subifds=len(levels) - 1, metadata=dict(axes="YX", PhysicalSizeX=pixel,
                PhysicalSizeY=pixel, PhysicalSizeXUnit="µm", PhysicalSizeYUnit="µm"))
            image.write((tile for _ in range(count)), shape=(height, width), dtype=tile.dtype,
                        tile=tile.shape, photometric="minisblack", compression="deflate", **options)


def copy_cells(source, destination):
    shutil.copyfile(source, destination)
    with ZipStore(destination, mode="a") as store:
        root = zarr.open_group(store=store, mode="r+")
        # Zarr permits implicit zero chunks. Make missing method chunks explicit
        # for readers that request the polygon methods directly from the ZIP.
        for _, group in root["polygon_sets"].groups():
            if "method" in group:
                method = group["method"]
                if method.nchunks_initialized == 0:
                    method[:] = method[:]
        return root["masks/1"].shape, root["cell_id"].shape[0]


def write_tile(group, ids, codes, xy, gene_count):
    n = len(ids)
    index = codes[ids]
    zeros = np.zeros(n, dtype="u4")
    arrays = dict(
        id=np.column_stack((ids, zeros)), uuid=ids[:, None],
        location=np.column_stack((xy[ids], zeros)).astype("f4"),
        gene_identity=index[:, None].astype("u2"),
        codeword_identity=np.column_stack((index, zeros)).astype("u2"),
        gene_offset=np.searchsorted(index, np.arange(gene_count + 1)).astype("u4"),
        quality_score=np.full((n, 1), 30, dtype="f4"),
        status=np.zeros((n, 1), dtype="u1"), valid=np.ones((n, 1), dtype="u1"))
    for name, array in arrays.items():
        group.create_array(name, data=array, chunks=array.shape)


def write_points(path, parquet, dataset_id):
    table = pq.read_table(parquet, columns=["feature_name", "x_location", "y_location"])
    if not len(table) or any(c.null_count for c in table.columns):
        raise ValueError("Expected nonempty transcript data with no missing genes or coordinates.")
    names = table["feature_name"].combine_chunks().dictionary_encode()
    genes = names.dictionary.cast("string").to_pylist()
    codes = names.indices.to_numpy()
    xy = np.column_stack([table[k].to_numpy() for k in ("x_location", "y_location")]).astype("f4")
    if not np.isfinite(xy).all() or len(genes) > 65535 or len(xy) >= 2**32:
        raise ValueError("Invalid coordinates or too many genes or transcripts for this format.")

    # Keep original row IDs while sorting each spatial tile by gene.
    x, y = np.floor(xy.T / 512).astype(np.int64)
    order = np.lexsort((codes, x, y)).astype("u4")
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(x[order]) | np.diff(y[order])), len(xy)]
    keys = [f"{x[i]},{y[i]}" for i in order[starts[:-1]]]
    with archive(path, name="RnaDataset", major_version=2, minor_version=0,
                 dataset_uuid=dataset_id, data_format=0, number_rnas=len(xy),
                 spatial_units="micron", fov_names=["SIMULATION"], number_genes=len(genes),
                 gene_names=genes, codeword_count=len(genes), codeword_gene_names=genes,
                 codeword_gene_mapping=list(range(len(genes))),
                 coordinate_space="refined-final_global_micron") as root:
        grids = root.create_group("grids", attributes=dict(
            grid_key_names=["grid_x_loc", "grid_y_loc"], number_levels=1,
            grid_size=[512.0], grid_keys=[keys], grid_number_objects=[np.diff(starts).tolist()]))
        level = grids.create_group("0")
        for key, start, end in zip(keys, starts, starts[1:]):
            write_tile(level.create_group(key), order[start:end], codes, xy, len(genes))

        origin = xy.min(axis=0)
        col, row = np.floor((xy - origin).T / 10).astype(np.int64)
        rows, cols = int(row.max()) + 1, int(col.max()) + 1
        density = sparse.csr_matrix((np.ones(len(xy), dtype="u4"), (codes * rows + row, col)),
                                    shape=(len(genes) * rows, cols))
        categories = ["Gene Expression", "Negative Control Codeword", "Negative Control Probe",
                      "Genomic Control", "Unassigned Codeword", "Deprecated Codeword", "Other"]
        flags = np.zeros((len(genes), len(categories)), dtype=bool)
        flags[:, 0] = True
        for kind in ("gene", "codeword"):
            group = root.create_group(f"density/{kind}", attributes={
                f"{kind}_names": genes, "grid_size": [10., 10.], "rows": rows, "cols": cols,
                "origin": dict(zip(("x", "y"), origin.tolist()))})
            for name, dtype in (("data", "u2"), ("indices", "u2"), ("indptr", "u4")):
                values = getattr(density, name)
                if values.max() > np.iinfo(dtype).max:
                    raise ValueError(f"Density {name} exceeds Xenium format range.")
                group.create_array(name, data=values.astype(dtype))
            root.create_array(f"{kind}_category", data=flags, attributes={"column_names": categories})
    return len(xy), len(genes)


def export(source, parquet, output):
    if output.resolve() == source.resolve():
        raise ValueError("Use a separate output directory to protect the original Xenium data.")
    manifest = json.loads((source / "experiment.xenium").read_text(encoding="utf-8-sig"))
    pixel = float(manifest["pixel_size"])
    dataset_id = str(uuid.uuid4())
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp, zarr.config.set({"array.write_empty_chunks": True}):
        folder = Path(tmp)
        shape, cells = copy_cells(source / "cells.zarr.zip", folder / "cells.zarr.zip")
        blank_image(folder / "morphology.ome.tif", shape, pixel)
        count, genes = write_points(folder / "transcripts.zarr.zip", parquet, dataset_id)
        metadata = dict(major_version=5, minor_version=1, patch_version=0,
                        analysis_sw_version="3.1.0", experiment_uuid=dataset_id,
                        analysis_uuid=dataset_id, roi_uuid=dataset_id, run_name="PolarExpress simulation",
                        region_name=source.name, num_cells=cells, pixel_size=pixel, z_step_size=1,
                        panel_name="Simulation", chemistry_version="v2",
                        images={"morphology_filepath": "morphology.ome.tif"},
                        xenium_explorer_files={"cells_zarr_filepath": "cells.zarr.zip",
                                               "transcripts_zarr_filepath": "transcripts.zarr.zip"})
        target = folder / "experiment.xenium"
        target.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        for file in folder.iterdir():
            if file != target:
                file.replace(output / file.name)
        target.replace(output / target.name)
    print(f"{cells} cells, {count} transcripts, {genes} genes. Open {output / 'experiment.xenium'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "parquet", "output"):
        parser.add_argument(name, type=Path)
    export(**vars(parser.parse_args()))

