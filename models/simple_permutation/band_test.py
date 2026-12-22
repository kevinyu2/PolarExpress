"""Test the union of target-facing bands when boundary areas overlap."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache, partial
from itertools import combinations
from math import comb

import numpy as np
from scipy.special import ndtr

from parallel import ordered_map, worker_pool
from permutation import PairScores, expected_counts, membership


@dataclass(frozen=True)
class CellAtoms:
    start: int
    masks: np.ndarray
    segments: int
    target_count: int

    @property
    def rows(self):
        return slice(self.start, self.start + len(self.masks))


@lru_cache(maxsize=64)
def exhaustive_labels(segments, k):
    subsets = np.array(list(combinations(range(segments), k)), dtype=np.int64)
    labels = np.zeros((len(subsets), segments), dtype=bool)
    labels[np.arange(len(labels))[:, None], subsets] = True
    return np.packbits(labels, axis=-1)


def random_labels(rng, n_cells, n_draws, segments, k):
    keys = rng.random((n_cells, n_draws, segments))
    winners = np.argpartition(keys, k - 1, axis=-1)[..., :k]
    selected = np.zeros(keys.shape, dtype=bool)
    np.put_along_axis(selected, winners, True, axis=-1)
    return np.packbits(selected, axis=-1)


def enumerated_moments(residuals, atoms, cap, rng):
    mean = np.zeros(residuals.shape[1])
    variance = np.zeros_like(mean)
    sampled = 0
    for cell in atoms:
        rows = residuals[cell.rows]
        present = np.unique(rows.indices)
        if not present.size:
            continue
        capped = comb(cell.segments, cell.target_count) > cap
        if capped:
            labels = random_labels(rng, 1, cap, cell.segments, cell.target_count)[0]
            sampled += 1
        else:
            labels = exhaustive_labels(cell.segments, cell.target_count)
        hits = np.any(labels[:, None, :] & cell.masks[None, :, :], axis=-1)
        stats = rows[:, present].T.tocsr() @ hits.T.astype(float)
        local_mean = stats.mean(axis=1)
        mean[present] += local_mean
        # The complete enumeration is a population; the capped sample estimates its variance.
        centered = np.where(np.ptp(stats, axis=1)[:, None] > 0, stats - local_mean[:, None], 0)
        variance[present] += np.square(centered).sum(axis=1) / (stats.shape[1] - int(capped))
    return mean, variance, sampled


@lru_cache(maxsize=64)
def inclusion_probabilities(segments, k):
    total = comb(segments, k)
    return np.array([1 - comb(segments - size, k) / total for size in range(segments + 1)])


def inclusion_mean(residuals, atoms):
    """Center empirical two-sided tails on the true union null mean."""
    probabilities = np.empty(residuals.shape[0])
    for cell in atoms:
        sizes = np.unpackbits(cell.masks, axis=1, count=cell.segments).sum(axis=1)
        probabilities[cell.rows] = inclusion_probabilities(cell.segments, cell.target_count)[sizes]
    return np.asarray(residuals.T @ probabilities).ravel()


def draw_groups(atoms):
    grouped = defaultdict(list)
    for cell in atoms:
        grouped[cell.segments, cell.target_count].append(cell)
    for (segments, k), cells in grouped.items():
        sizes = [len(cell.masks) for cell in cells]
        owners = np.repeat(np.arange(len(cells)), sizes)
        rows = np.concatenate([np.arange(cell.rows.start, cell.rows.stop) for cell in cells])
        yield segments, k, len(cells), owners, rows, np.concatenate([cell.masks for cell in cells])


def empirical_scores(residuals, atoms, observed, permutations, rng, backend):
    if not residuals.nnz:
        missing = np.full(observed.shape, np.nan)
        zeros = np.zeros(observed.shape)
        return missing, missing, zeros, zeros
    xp, csr = backend
    # Generate fixed-size subsets on CPU, then run the sparse product on the selected backend.
    mean = xp.asarray(inclusion_mean(residuals, atoms))
    observed = xp.asarray(observed) - mean
    threshold = xp.abs(observed) - (1e-9 + 1e-12 * xp.abs(observed))
    n_atoms, n_genes = residuals.shape
    product = csr(residuals.T.tocsr())
    groups = list(draw_groups(atoms))
    sums = xp.zeros(n_genes)
    squares = xp.zeros(n_genes)
    extreme = xp.zeros(n_genes, dtype=xp.int64)
    batch_size = max(1, min(64, 1_000_000 // max(n_atoms, n_genes, 1)))
    for start in range(0, permutations, batch_size):
        size = min(batch_size, permutations - start)
        hits = np.zeros((n_atoms, size), dtype=float, order="F")
        for segments, k, count, owners, rows, masks in groups:
            labels = random_labels(rng, count, size, segments, k)
            hits[rows] = np.any(labels[owners] & masks[:, None, :], axis=-1)
        stats = product @ xp.asarray(hits) - mean[:, None]
        sums += stats.sum(axis=1)
        squares += (stats * stats).sum(axis=1)
        extreme += (xp.abs(stats) >= threshold[:, None]).sum(axis=1)
    variance = xp.maximum(0, (squares - sums * sums / permutations) / (permutations - 1))
    host = np.asarray if xp is np else xp.asnumpy
    variance = host(variance)
    sd = np.sqrt(variance)
    p = host((1 + extreme) / (1 + permutations))
    p = np.where(sd > 0, p, np.nan)
    z = np.divide(host(observed - sums / permutations), sd,
                  out=np.full(n_genes, np.nan), where=sd > 0)
    return p, z, host(mean + sums / permutations), variance


def pair_cells(table):
    pairs = defaultdict(list)
    for cell, (focal, labels) in enumerate(zip(table.cell_types, table.segment_types)):
        types = np.asarray(labels, dtype=object)
        for neighbor in set(labels) - {None, "open"}:
            target = types == neighbor
            k = int(target.sum())
            if k < len(labels):
                pairs[focal, neighbor].append((cell, len(labels), k, np.packbits(target)))
    return pairs


def test_band_pairs(table, permutations, seed, *, no_simulation, cap, workers, backend, retain_cell_counts=True):
    order = np.argsort(table.atom_cells, kind="stable")
    offsets = np.r_[0, np.cumsum(np.bincount(table.atom_cells, minlength=len(table.cell_ids)))]
    pairs = pair_cells(table)
    pair_workers = workers if no_simulation or backend[0] is np else 1

    def design(eligible, *, collect_atoms):
        cells, rows, cell_index, observed_flags, atoms = [], [], [], [], []
        start = 0
        for local, (cell, segments, k, targets) in enumerate(eligible):
            cells.append(cell)
            positions = order[offsets[cell]:offsets[cell + 1]]
            if not positions.size:
                continue
            masks = np.frombuffer(b"".join(table.masks[i] for i in positions), dtype=np.uint8).reshape(len(positions), -1)
            rows.extend(positions)
            cell_index.extend([local] * len(positions))
            observed_flags.extend(np.any(masks & targets, axis=1))
            if collect_atoms:
                atoms.append(CellAtoms(start, masks, segments, k))
            start += len(positions)

        return (np.asarray(cells), np.asarray(rows, dtype=np.int64), np.asarray(cell_index, dtype=np.int64),
                np.asarray(observed_flags, dtype=bool), atoms)

    def reported_cell_counts(eligible, genes):
        cells, rows, cell_index, selected, _ = design(eligible, collect_atoms=False)
        all_counts = table.counts[rows]
        row_totals = np.asarray(all_counts.sum(axis=1)).ravel()
        counts = all_counts[:, genes]
        del all_counts
        by_cell = membership(cell_index, len(cells))
        expected = expected_counts(counts, cell_index, by_cell, row_totals=row_totals)
        target_cells = by_cell[:, selected]
        return target_cells @ counts[selected], target_cells @ expected[selected]

    def evaluate(job):
        pair_index, (focal, neighbor) = job
        eligible = pairs[focal, neighbor]
        cells, rows, cell_index, selected, atoms = design(eligible, collect_atoms=True)
        counts = table.counts[rows]
        by_cell = membership(cell_index, len(cells))
        expected = expected_counts(counts, cell_index, by_cell)
        if retain_cell_counts:
            target_cells = by_cell[:, selected]
            obs_cell = target_cells @ counts[selected]
            exp_cell = target_cells @ expected[selected]
            obs = np.asarray(obs_cell.sum(axis=0)).ravel()
            exp = np.asarray(exp_cell.sum(axis=0)).ravel()
            loader = None
        else:
            obs = np.asarray(counts[selected].sum(axis=0)).ravel()
            exp = np.asarray(expected[selected].sum(axis=0)).ravel()
            obs_cell = exp_cell = None
            loader = partial(reported_cell_counts, eligible)
        residuals = counts - expected
        del counts, expected, by_cell
        residuals.data[np.abs(residuals.data) < 1e-12] = 0
        residuals.eliminate_zeros()
        rng = np.random.default_rng(np.random.SeedSequence([seed, pair_index]))
        sampled = None
        if no_simulation:
            mean, variance, sampled = enumerated_moments(residuals, atoms, cap, rng)
            z = np.divide(obs - exp - mean, np.sqrt(variance), out=np.full(len(obs), np.nan), where=variance > 0)
            p = 2 * ndtr(-np.abs(z))
        else:
            p, z, mean, variance = empirical_scores(residuals, atoms, obs - exp, permutations, rng, backend)
        return PairScores(focal, neighbor, cells, obs_cell, exp_cell, obs, exp, p, z,
                          sampled, mean, variance, loader)

    with worker_pool(pair_workers) as executor:
        yield from ordered_map(evaluate, enumerate(sorted(pairs)), executor, pair_workers)
