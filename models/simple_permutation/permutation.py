"""Fit the directional enrichment test to sparse region-by-depth counts."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse


@dataclass(frozen=True)
class Region:
    cell: int
    neighbor_type: str | None


@dataclass(frozen=True)
class CountTable:
    cell_ids: list[str]
    cell_types: list[str]
    regions: list[Region]
    genes: list[str]
    # One row per boundary region, including regions with zero transcripts.
    counts: sparse.csr_matrix


@dataclass(frozen=True)
class PairScores:
    focal: str
    neighbor: str
    cells: np.ndarray
    observed_by_cell: sparse.csr_matrix
    expected_by_cell: sparse.csr_matrix
    observed: np.ndarray
    expected: np.ndarray
    p: np.ndarray
    z: np.ndarray


def membership(indices, size):
    """Return a sparse group-by-row matrix for a mapping from rows to groups."""
    return sparse.csr_matrix((np.ones(len(indices)), (indices, np.arange(len(indices)))),
                             shape=(size, len(indices)))


def ratio(observed, expected):
    return np.divide(observed, expected, out=np.full(np.shape(expected), np.nan), where=expected > 0)


def bh_adjust(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p, kind="stable")
    adjusted = np.empty_like(p)
    scaled = p[order] * len(p) / np.arange(1, len(p) + 1)
    adjusted[order] = np.minimum(1, np.minimum.accumulate(scaled[::-1])[::-1])
    return adjusted


def choose_backend(device):
    if device != "cpu":
        try:
            import cupy
            from cupyx.scipy.sparse import csr_matrix

            if cupy.cuda.runtime.getDeviceCount():
                return cupy, csr_matrix
        except (ImportError, OSError, RuntimeError):
            if device == "gpu":
                raise
        if device == "gpu":
            raise RuntimeError("No CUDA device is visible to CuPy.")
    return np, sparse.csr_matrix


def region_groups(cell_index, target):
    """Group cells by their numbers of regions and B-facing regions."""
    cells = int(cell_index.max()) + 1
    sizes = np.bincount(cell_index, minlength=cells)
    target_sizes = np.bincount(cell_index[target], minlength=cells)
    offsets = np.r_[0, np.cumsum(sizes)]
    rows = np.argsort(cell_index, kind="stable")
    for size, draws in np.unique(np.column_stack([sizes, target_sizes]), axis=0):
        starts = offsets[:-1][(sizes == size) & (target_sizes == draws)]
        yield rows[starts[:, None] + np.arange(size)], int(draws)


def permutation_scores(residuals, cell_index, target, observed, permutations, rng, backend):
    xp, csr = backend
    residuals = csr(residuals.T.tocsr())
    groups = [(xp.asarray(rows), draws) for rows, draws in region_groups(cell_index, target)]
    n_regions = len(cell_index)
    n_genes = len(observed)
    # Limit the dense selection/work matrices without densifying gene counts.
    batch_size = max(1, min(64, 1_000_000 // max(n_regions, n_genes)))
    sums = xp.zeros(n_genes)
    squares = xp.zeros(n_genes)
    extreme = xp.zeros(n_genes, dtype=xp.int64)
    threshold = xp.asarray(np.abs(observed) - (1e-9 + 1e-12 * np.abs(observed)))

    for start in range(0, permutations, batch_size):
        size = min(batch_size, permutations - start)
        draws = xp.zeros((n_regions, size), dtype=xp.float64, order="F")
        columns = xp.arange(size)[None, None, :]
        for rows, k in groups:
            keys = rng.random((*rows.shape, size))
            winners = xp.argpartition(keys, k - 1, axis=1)[:, :k, :]
            draws[rows[xp.arange(len(rows))[:, None, None], winners], columns] = 1
        stats = residuals @ draws
        extreme += (xp.abs(stats) >= threshold[:, None]).sum(axis=1)
        sums += stats.sum(axis=1)
        squares += (stats * stats).sum(axis=1)

    mean = sums / permutations
    deviation = xp.sqrt(xp.maximum(0, (squares - sums * mean) / (permutations - 1)))
    host = np.asarray if xp is np else xp.asnumpy
    deviation = host(deviation)
    z = np.divide(observed - host(mean), deviation, out=np.full(n_genes, np.nan), where=deviation > 0)
    return host((1 + extreme) / (1 + permutations)), z


def test_pairs(table, permutations, seed, device):
    backend = choose_backend(device)
    xp, _ = backend
    rng = np.random.default_rng(seed) if xp is np else xp.random.default_rng(seed)
    if not table.regions:
        return
    owner = np.asarray([region.cell for region in table.regions])
    cell_types = np.asarray(table.cell_types)
    neighbor_types = np.asarray([region.neighbor_type for region in table.regions], dtype=object)
    counts_per_cell = np.bincount(owner, minlength=len(cell_types))

    for focal in sorted(set(cell_types)):
        focal_cells = cell_types == focal
        for neighbor in sorted(set(neighbor_types[focal_cells[owner]]) - {"open", None}):
            target = neighbor_types == neighbor
            n_target = np.bincount(owner[target], minlength=len(cell_types))
            cells = np.flatnonzero(focal_cells & (n_target > 0) & (n_target < counts_per_cell))
            if not cells.size:
                continue
            selected = np.flatnonzero(np.isin(owner, cells))
            target = target[selected]
            cell_index = np.searchsorted(cells, owner[selected])
            counts = table.counts[selected]
            by_cell = membership(cell_index, len(cells))
            cell_counts = by_cell @ counts
            row_totals = np.asarray(counts.sum(axis=1)).ravel()
            cell_totals = np.asarray(cell_counts.sum(axis=1)).ravel()[cell_index]
            fraction = np.divide(row_totals, cell_totals, out=np.zeros_like(row_totals, dtype=float),
                                 where=cell_totals > 0)
            expected = cell_counts[cell_index].multiply(fraction[:, None]).tocsr()

            obs_cell = by_cell[:, target] @ counts[target]
            exp_cell = by_cell[:, target] @ expected[target]
            obs = np.asarray(obs_cell.sum(axis=0)).ravel()
            exp = np.asarray(exp_cell.sum(axis=0)).ravel()
            p, z = permutation_scores(counts - expected, cell_index, target, obs - exp, permutations, rng, backend)
            yield PairScores(focal, neighbor, cells, obs_cell, exp_cell, obs, exp, p, z)
