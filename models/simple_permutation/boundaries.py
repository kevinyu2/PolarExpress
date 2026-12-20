"""Partition cell perimeters into contact and open stretches."""

from collections import defaultdict

import numpy as np
from shapely import distance, line_interpolate_point, line_locate_point, points, union_all
from shapely.ops import substring
from shapely.strtree import STRtree

from contact_geometry import contact_arcs, iter_parts
from parallel import batches, ordered_map, worker_pool


CONTACT = 2.0
SPLIT = 3.0
MIN_LENGTH = 1.0
SWITCH_TOLERANCE = 0.02  # µm of arc length in which a contested handoff is localized


def arc_intervals(ring, arc):
    xy = np.asarray(arc.coords)
    positions = line_locate_point(ring, points(xy))
    for start, stop, length in zip(positions, positions[1:], np.linalg.norm(np.diff(xy, axis=0), axis=1)):
        lo, hi = sorted((start, stop))
        if hi - lo <= length + 1e-7:
            yield lo, hi
        else:
            yield hi, ring.length
            yield 0, lo


def resolve(ring, start, stop, candidates, outlines):
    if len(candidates) < 2:
        yield start, stop, next(iter(candidates), None)
        return

    lo, hi = np.array([start]), np.array([stop])
    candidates = np.asarray(candidates)
    resolved = []
    while len(lo):
        mid = (lo + hi) / 2
        probes = line_interpolate_point(ring, mid)
        separations = distance(probes[:, None], outlines[candidates])
        ranked = np.argsort(separations, axis=1, kind="stable")[:, :2]
        closest = np.take_along_axis(separations, ranked, axis=1)
        margin = closest[:, 1] - closest[:, 0]
        # Distances are 1-Lipschitz along the perimeter. This margin certifies the winner.
        done = (margin > hi - lo) | (hi - lo <= SWITCH_TOLERANCE)
        resolved.extend((lo[i], hi[i], candidates[ranked[i, 0]] if margin[i] > 1e-9 else None)
                        for i in np.flatnonzero(done))
        split = ~done
        lo, hi = np.r_[lo[split], mid[split]], np.r_[mid[split], hi[split]]
    yield from sorted(resolved, key=lambda span: span[0])


def merged_spans(spans):
    merged = []
    for start, stop, owner in spans:
        if merged and merged[-1][2] == owner:
            merged[-1] = (merged[-1][0], stop, owner)
        else:
            merged.append((start, stop, owner))
    return merged


def stitch_ring(ring, spans):
    if len(spans) > 1 and spans[0][2] == spans[-1][2]:
        _, first_end, owner = spans[0]
        last_start, _, _ = spans[-1]
        yield union_all([substring(ring, last_start, ring.length), substring(ring, 0, first_end)]), owner
        spans = spans[1:-1]
    for start, stop, owner in spans:
        yield substring(ring, start, stop), owner


def boundary_regions(ring, neighbors, outlines):
    starts, stops = defaultdict(set), defaultdict(set)
    # Use counts because consecutive segments on an arc share endpoints.
    intervals = []
    for neighbor in neighbors:
        for arc in contact_arcs(ring, outlines[neighbor], CONTACT, SPLIT, 0):
            for start, stop in arc_intervals(ring, arc):
                if stop - start > 1e-9:
                    index = len(intervals)
                    intervals.append(neighbor)
                    starts[start].add(index)
                    stops[stop].add(index)

    active = set()
    spans = []
    breaks = sorted({0., ring.length, *starts, *stops})
    for start, stop in zip(breaks, breaks[1:]):
        active.difference_update(stops[start])
        active.update(starts[start])
        candidates = sorted({intervals[index] for index in active})
        spans.extend(resolve(ring, start, stop, candidates, outlines))

    # Test close length after allocating contested stretches, including across the ring seam.
    merged = merged_spans(spans)
    short = [geometry for geometry, owner in stitch_ring(ring, merged)
             if owner is not None and geometry.intersection(outlines[owner].buffer(CONTACT)).length < MIN_LENGTH - 1e-9]
    if short:
        rejected = union_all(short)
        merged = merged_spans((start, stop, None if rejected.distance(ring.interpolate((start + stop) / 2)) < 1e-8
                               else owner) for start, stop, owner in merged)
    return list(stitch_ring(ring, merged))


def cell_regions(cells, focal_ids, workers=1):
    ids = sorted(cells)
    rings = [[ring for part in iter_parts(cells[cell_id], "Polygon")
              for ring in (part.exterior, *part.interiors)] for cell_id in ids]
    outlines = np.asarray([union_all(parts) for parts in rings], dtype=object)
    index = STRtree(outlines)
    def build_batch(items):
        hits, adjacent = index.query(outlines[np.asarray(items)], predicate="dwithin", distance=CONTACT)
        neighbors = [[] for _ in items]
        for local, other in zip(hits, adjacent):
            if items[local] != other:
                neighbors[local].append(other)
        return [(ids[i], [(geometry, None if owner is None else ids[owner])
                          for ring in rings[i] for geometry, owner in boundary_regions(ring, nearby, outlines)])
                for i, nearby in zip(items, neighbors)]

    focal = (i for i, cell_id in enumerate(ids) if cell_id in focal_ids)
    with worker_pool(workers) as executor:
        for batch in ordered_map(build_batch, batches(focal, 32), executor, workers):
            yield from batch


def nearest_regions(index, xy):
    """Resolve equal-distance transcript assignments by stable perimeter region order."""
    matches, distances = index.query_nearest(points(xy), all_matches=True, return_distance=True)
    assigned = np.full(len(xy), len(index.geometries), dtype=np.int64)
    depth = np.empty(len(xy))
    np.minimum.at(assigned, matches[0], matches[1])
    depth[matches[0]] = distances
    return assigned, depth
