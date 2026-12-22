"""Fit the directional enrichment test to sparse boundary-region counts."""

from collections.abc import Callable
from dataclasses import dataclass
import sys

import numpy as np
from scipy import sparse
from scipy.special import ndtr

from parallel import ordered_map, worker_pool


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
    observed_by_cell: sparse.csr_matrix | None
    expected_by_cell: sparse.csr_matrix | None
    observed: np.ndarray
    expected: np.ndarray
    p: np.ndarray
    z: np.ndarray
    sampled_cells: int | None = None
    null_mean: np.ndarray | None = None
    null_variance: np.ndarray | None = None
    cell_count_loader: Callable[[np.ndarray], tuple[sparse.csr_matrix, sparse.csr_matrix]] | None = None


def membership(indices, size):
    """Return a sparse group-by-row matrix for a mapping from rows to groups."""
    return sparse.csr_matrix((np.ones(len(indices)), (indices, np.arange(len(indices)))),
                             shape=(size, len(indices)))


def expected_counts(counts, cell_index, by_cell, *, row_totals=None):
    cell_counts = by_cell @ counts
    if row_totals is None:
        row_totals = np.asarray(counts.sum(axis=1)).ravel()
        cell_totals = np.asarray(cell_counts.sum(axis=1)).ravel()
    else:
        cell_totals = np.asarray(by_cell @ row_totals).ravel()
    cell_totals = cell_totals[cell_index]
    fraction = np.divide(row_totals, cell_totals, out=np.zeros_like(row_totals, dtype=float),
                         where=cell_totals > 0)
    return cell_counts[cell_index].multiply(fraction[:, None]).tocsr()


def ratio(observed, expected):
    return np.divide(observed, expected, out=np.full(np.shape(expected), np.nan), where=expected > 0)


def bh_adjust(p):
    p = np.asarray(p, dtype=float)
    finite = np.flatnonzero(np.isfinite(p))
    order = finite[np.argsort(p[finite], kind="stable")]
    adjusted = np.full_like(p, np.nan)
    scaled = p[order] * len(order) / np.arange(1, len(order) + 1)
    adjusted[order] = np.minimum(1, np.minimum.accumulate(scaled[::-1])[::-1])
    return adjusted


def choose_backend(device):
    if device == "cpu":
        return np, sparse.csr_matrix
    try:
        import cupy
        from cupyx.scipy.sparse import csr_matrix

        if not cupy.cuda.runtime.getDeviceCount():
            raise RuntimeError("No CUDA device is visible to CuPy")
        # Exercise the same sparse/dense operation used by the permutations.
        probe = csr_matrix(sparse.eye(1, format="csr")) @ cupy.ones((1, 2), dtype=cupy.float64)
        probe.get()
    except Exception as error:
        if device == "gpu":
            raise RuntimeError(f"GPU initialization failed: {error}\n"
                               "Check CUDA compatibility on an allocated GPU node, or use --device cpu.") from error
        print(f"CUDA unavailable; using CPU: {error}", file=sys.stderr, flush=True)
        return np, sparse.csr_matrix
    return cupy, csr_matrix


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


def null_variance(residuals, cell_index, target):
    """Exact variance of the sum when each cell draws a fixed number of regions."""
    size = np.bincount(cell_index).astype(float)
    k = np.bincount(cell_index[target], minlength=len(size))
    weights = k * (size - k) / (size * (size - 1))
    return np.asarray(residuals.multiply(residuals).T @ weights[cell_index]).ravel()


def normal_scores(residuals, cell_index, target, observed):
    variance = null_variance(residuals, cell_index, target)
    variable = variance > 0
    z = np.divide(observed, np.sqrt(variance), out=np.full(observed.shape, np.nan), where=variable)
    p = np.ones(observed.shape)
    p[variable] = 2 * ndtr(-np.abs(z[variable]))
    return p, z


def test_pairs(table, permutations, seed, device, *, no_simulation=False, workers=1, backend=None):
    if not table.regions:
        return
    if no_simulation:
        backend = np, sparse.csr_matrix
    elif backend is None:
        backend = choose_backend(device)
    xp, _ = backend
    # A single GPU does the permutations for one pair at a time.
    pair_workers = workers if xp is np else 1
    owner = np.asarray([region.cell for region in table.regions])
    cell_types = np.asarray(table.cell_types)
    neighbor_types = np.asarray([region.neighbor_type for region in table.regions], dtype=object)
    counts_per_cell = np.bincount(owner, minlength=len(cell_types))

    def candidate_pairs():
        for focal in sorted(set(cell_types)):
            focal_rows = np.flatnonzero((cell_types == focal)[owner])
            focal_neighbors = neighbor_types[focal_rows]
            for neighbor in sorted(set(focal_neighbors) - {"open", None}):
                yield focal, neighbor, focal_rows, focal_neighbors

    def evaluate(job):
        pair_index, (focal, neighbor, focal_rows, focal_neighbors) = job
        target_rows = focal_neighbors == neighbor
        focal_owner = owner[focal_rows]
        n_target = np.bincount(focal_owner[target_rows], minlength=len(cell_types))
        eligible = (n_target > 0) & (n_target < counts_per_cell)
        cells = np.flatnonzero(eligible)
        if not cells.size:
            return None
        included = eligible[focal_owner]
        target = target_rows[included]
        cell_index = np.searchsorted(cells, focal_owner[included])
        counts = table.counts[focal_rows[included]]
        by_cell = membership(cell_index, len(cells))
        expected = expected_counts(counts, cell_index, by_cell)
        obs_cell = by_cell[:, target] @ counts[target]
        exp_cell = by_cell[:, target] @ expected[target]
        obs = np.asarray(obs_cell.sum(axis=0)).ravel()
        exp = np.asarray(exp_cell.sum(axis=0)).ravel()
        residuals = counts - expected
        if no_simulation:
            p, z = normal_scores(residuals, cell_index, target, obs - exp)
        else:
            # Give a pair the same stream regardless of worker scheduling.
            pair_seed = np.random.SeedSequence([seed, pair_index]).generate_state(1)[0]
            rng = xp.random.default_rng(int(pair_seed))
            p, z = permutation_scores(residuals, cell_index, target, obs - exp, permutations, rng, backend)
        return PairScores(focal, neighbor, cells, obs_cell, exp_cell, obs, exp, p, z)

    with worker_pool(pair_workers) as executor:
        for result in ordered_map(evaluate, enumerate(candidate_pairs()), executor, pair_workers):
            if result is not None:
                yield result
