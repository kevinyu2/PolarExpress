"""Partition cell perimeters into contact and open stretches."""

from collections import defaultdict

import numpy as np
from shapely import distance, points, union_all
from shapely.geometry import Point
from shapely.ops import substring
from shapely.strtree import STRtree

from contact_geometry import contact_arcs, iter_parts


CONTACT = 2.0
SPLIT = 3.0
MIN_LENGTH = 1.0
SWITCH_TOLERANCE = 0.02  # µm of arc length in which a contested handoff is localized


def arc_intervals(ring, arc):
    xy = np.asarray(arc.coords)
    positions = [ring.project(Point(point)) for point in xy]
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

    stack = [(start, stop)]
    while stack:
        lo, hi = stack.pop()
        mid = (lo + hi) / 2
        separations = distance(ring.interpolate(mid), outlines[candidates])
        first, second = np.argsort(separations, kind="stable")[:2]
        margin = separations[second] - separations[first]
        # Distances are 1-Lipschitz along the perimeter. This margin certifies the winner.
        if margin > hi - lo or hi - lo <= SWITCH_TOLERANCE:
            yield lo, hi, candidates[first] if margin > 1e-9 else None
        else:
            stack.extend([(mid, hi), (lo, mid)])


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


def cell_regions(cells, focal_ids):
    ids = sorted(cells)
    rings = [[ring for part in iter_parts(cells[cell_id], "Polygon")
              for ring in (part.exterior, *part.interiors)] for cell_id in ids]
    outlines = np.asarray([union_all(parts) for parts in rings], dtype=object)
    index = STRtree(outlines)
    for i, cell_id in enumerate(ids):
        if cell_id not in focal_ids:
            continue
        neighbors = [int(j) for j in index.query(outlines[i], predicate="dwithin", distance=CONTACT) if i != j]
        yield cell_id, [(geometry, None if owner is None else ids[owner])
                        for ring in rings[i] for geometry, owner in boundary_regions(ring, neighbors, outlines)]


def nearest_regions(index, xy):
    """Resolve equal-distance transcript assignments by stable perimeter region order."""
    matches, distances = index.query_nearest(points(xy), all_matches=True, return_distance=True)
    assigned = np.full(len(xy), len(index.geometries), dtype=np.int64)
    depth = np.empty(len(xy))
    np.minimum.at(assigned, matches[0], matches[1])
    depth[matches[0]] = distances
    return assigned, depth
