"""Write synthetic mask, molecule and morphology layers in Xenium-style formats."""

import json
from contextlib import contextmanager

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import tifffile
import zarr
from rasterio.features import rasterize
from rasterio.transform import Affine
from scipy import sparse
from scipy.ndimage import gaussian_filter
from shapely.geometry.polygon import orient
from zarr.storage import ZipStore


PIXEL_UM = .25
DATASET = "24a7a408-4591-4630-8ce9-ff2500000001"


@contextmanager
def archive(path, **attrs):
    with ZipStore(path, mode="w") as store:
        yield zarr.open_group(store=store, mode="w", zarr_format=2, attributes=attrs)


def matrix_arrays(group, matrix, index_dtype):
    group.create_array("data", data=matrix.data.astype(np.uint32))
    group.create_array("indices", data=matrix.indices.astype(index_dtype))
    group.create_array("indptr", data=matrix.indptr.astype(np.uint32))


def write_masks(folder, ids, cells, counts):
    width = int(np.ceil(max(cell.bounds[2] for cell in cells) / PIXEL_UM)) + 32
    height = int(np.ceil(max(cell.bounds[3] for cell in cells) / PIXEL_UM)) + 32
    transform = Affine.scale(PIXEL_UM)
    nuclei = [cell.centroid.buffer(min(cell.bounds[2] - cell.bounds[0], cell.bounds[3] - cell.bounds[1]) * .22,
                                  quad_segs=4) for cell in cells]
    with archive(folder / "cells.zarr.zip", major_version=3, minor_version=0, number_cells=len(cells),
                 spatial_units="microns", polygon_set_names=["nucleus", "cell"],
                 polygon_set_display_names=["Nucleus boundaries", "Cell boundaries"],
                 polygon_set_descriptions=["Synthetic nuclei", "Synthetic cell masks"],
                 segmentation_methods=["Synthetic geometry"]) as root:
        root.create_array("cell_id", data=ids)
        summary = np.array([[cell.centroid.x, cell.centroid.y, cell.area, core.centroid.x,
                             core.centroid.y, core.area, 0, 1] for cell, core in zip(cells, nuclei)])
        root.create_array("cell_summary", data=summary, attributes={"column_names": [
            "cell_centroid_x", "cell_centroid_y", "cell_area", "nucleus_centroid_x",
            "nucleus_centroid_y", "nucleus_area", "z_level", "nucleus_count"]})
        root.create_array("masks/homogeneous_transform", data=np.diag([1 / PIXEL_UM, 1 / PIXEL_UM, 1, 1]).astype("f4"))
        for i, polygons in enumerate((nuclei, cells)):
            mask = rasterize(((geometry, j + 1) for j, geometry in enumerate(polygons)),
                             out_shape=(height, width), transform=transform, dtype="uint32")
            root.create_array(f"masks/{i}", data=mask, chunks=(256, 256))
            entries = [np.asarray(orient(p, sign=1).exterior.coords, dtype=np.float32).ravel() for p in polygons]
            group = root.create_group(f"polygon_sets/{i}")
            group.create_array("cell_index", data=np.arange(len(cells), dtype=np.uint32))
            group.create_array("method", data=np.zeros(len(cells), dtype=np.uint32))
            group.create_array("num_vertices", data=np.array([len(xy) // 2 for xy in entries], dtype=np.int32))
            group.create_array("vertices", data=np.stack(entries))
            if i == 0:
                dapi = np.rint(gaussian_filter((mask > 0).astype(np.float32), 2) * 48000).astype(np.uint16)

    pq.write_table(pa.table(dict(cell_id=counts[0], x_centroid=summary[:, 0], y_centroid=summary[:, 1],
                                 cell_area=summary[:, 2], nucleus_area=summary[:, 5], transcript_counts=counts[1])),
                   folder / "cells.parquet")
    with tifffile.TiffWriter(folder / "morphology.ome.tif", ome=True) as image:
        image.write(dapi, tile=(128, 128), compression="deflate", subifds=2, photometric="minisblack",
                    metadata={"axes": "YX", "PhysicalSizeX": PIXEL_UM, "PhysicalSizeY": PIXEL_UM,
                              "PhysicalSizeXUnit": "µm", "PhysicalSizeYUnit": "µm"})
        for scale in (2, 4):
            image.write(dapi[::scale, ::scale], tile=(128, 128), compression="deflate", subfiletype=1,
                        photometric="minisblack")
    return width, height


def write_molecules(folder, locations, codes, genes, width, height):
    n = len(locations)
    with archive(folder / "transcripts.zarr.zip", name="RnaDataset", major_version=2, minor_version=0,
                 dataset_uuid=DATASET, data_format=0, number_rnas=n, spatial_units="micron", fov_names=["SYNTHETIC"],
                 number_genes=len(genes), gene_names=genes, codeword_count=len(genes),
                 codeword_gene_mapping=list(range(len(genes))), codeword_gene_names=genes,
                 coordinate_space="refined-final_global_micron") as root:
        root.create_group("grids", attributes=dict(grid_key_names=["grid_x_loc", "grid_y_loc"], number_levels=1,
                                                   grid_size=[512.0], grid_keys=[["0,0"]], grid_number_objects=[[n]]))
        level = root.create_group("grids/0/0,0")
        order = np.argsort(codes, kind="stable")
        indices = np.arange(n, dtype=np.uint32)
        level.create_array("id", data=np.column_stack([indices[order], np.zeros(n, dtype=np.uint32)]))
        level.create_array("uuid", data=indices[order, None])
        level.create_array("location", data=np.column_stack([locations[order], np.zeros(n)]).astype("f4"))
        level.create_array("gene_identity", data=codes[order, None].astype("u2"))
        level.create_array("codeword_identity", data=np.column_stack([codes[order], np.zeros(n)]).astype("u2"))
        level.create_array("gene_offset", data=np.searchsorted(codes[order], np.arange(len(genes) + 1)).astype("u4"))
        level.create_array("quality_score", data=np.full((n, 1), 30, dtype=np.float32))
        level.create_array("status", data=np.zeros((n, 1), dtype=np.uint8))
        level.create_array("valid", data=np.ones((n, 1), dtype=np.uint8))
        ny, nx = int(np.ceil(height * PIXEL_UM / 10)), int(np.ceil(width * PIXEL_UM / 10))
        x, y = (locations / 10).astype(int).T
        density = sparse.csr_matrix((np.ones(n, dtype=np.uint16), (codes * ny + y, x)), shape=(len(genes)*ny, nx))
        for name, key in (("gene", "gene_names"), ("codeword", "codeword_names")):
            group = root.create_group(f"density/{name}", attributes={key: genes, "grid_size": [10., 10.],
                                      "rows": ny, "cols": nx, "origin": {"x": 0., "y": 0.}})
            matrix_arrays(group, density, np.uint16)
        categories = np.zeros((len(genes), 7), dtype=bool)
        categories[:, 0] = True
        for name in ("codeword_category", "gene_category"):
            root.create_array(name, data=categories, attributes={"column_names": ["Gene Expression",
                "Negative Control Codeword", "Negative Control Probe", "Genomic Control", "Unassigned Codeword",
                "Deprecated Codeword", "Other"]})


def write_viewer_files(folder, cells, types, transcripts, genes):
    cell_names = list(cells)
    ids = np.column_stack([np.arange(1, len(cells) + 1, dtype=np.uint32), np.ones(len(cells), dtype=np.uint32)])
    cell_lookup = {name: index for index, name in enumerate(cell_names)}
    gene_lookup = {name: index for index, name in enumerate(genes)}
    cell_ids, names, x, y = zip(*transcripts)
    codes = np.array([gene_lookup[name] for name in names])
    columns = np.array([cell_lookup[name] for name in cell_ids])
    counts = sparse.csr_matrix((np.ones(len(codes), dtype=np.uint32), (codes, columns)), shape=(len(genes), len(cells)))
    width, height = write_masks(folder, ids, list(cells.values()), (cell_names, np.asarray(counts.sum(axis=0)).ravel()))
    write_molecules(folder, np.column_stack([x, y]), codes, genes, width, height)

    groups = sorted(set(types.values()))
    clusters = [np.flatnonzero(np.asarray(list(types.values())) == label) for label in groups]
    with archive(folder / "analysis.zarr.zip") as root:
        grouping = root.create_group("cell_groups", attributes=dict(major_version=1, minor_version=0,
                                     number_groupings=1, grouping_names=["gene_expression_graphclust"], group_names=[groups]))
        grouping.create_array("0/indices", data=np.concatenate(clusters).astype("u4"))
        grouping.create_array("0/indptr", data=np.r_[0, np.cumsum([len(c) for c in clusters])].astype("u4"))
    with archive(folder / "cell_feature_matrix.zarr.zip") as root:
        matrix = root.create_group("cell_features", attributes=dict(major_version=1, minor_version=1,
                                   number_cells=len(cells), number_features=len(genes), feature_keys=genes,
                                   feature_ids=genes, feature_types=["Gene Expression"] * len(genes)))
        matrix.create_array("cell_id", data=ids)
        matrix_arrays(matrix, counts, np.uint32)
        matrix_arrays(matrix.create_group("csc"), counts.tocsc(), np.uint16)

    manifest = dict(major_version=5, minor_version=1, patch_version=0, analysis_sw_version="3.1.0",
                    experiment_uuid=DATASET, analysis_uuid=DATASET, roi_uuid=DATASET,
                    run_name="PolarExpress synthetic", region_name="Synthetic test slice", num_cells=len(cells),
                    pixel_size=PIXEL_UM, z_step_size=1, panel_name="Synthetic", chemistry_version="v2",
                    images={"morphology_filepath": "morphology.ome.tif"},
                    xenium_explorer_files={"transcripts_zarr_filepath": "transcripts.zarr.zip",
                                           "cells_zarr_filepath": "cells.zarr.zip",
                                           "cell_features_zarr_filepath": "cell_feature_matrix.zarr.zip",
                                           "analysis_zarr_filepath": "analysis.zarr.zip"})
    (folder / "experiment.xenium").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
