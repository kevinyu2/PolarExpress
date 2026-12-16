"""Contact arcs and radial bands derived from Xenium mask polygons."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from shapely import intersects_xy, line_merge, make_valid, union_all
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import substring
from shapely.strtree import STRtree


@dataclass(frozen=True)
class ContactSide:
    cell_id: str
    inner_edge: np.ndarray
    outer_edge: np.ndarray
    cone: Polygon
    footprint: Polygon


def iter_parts(geometry, kind):
    if geometry.geom_type == kind and not geometry.is_empty:
        yield geometry
    elif hasattr(geometry, "geoms"):
        for part in geometry.geoms:
            yield from iter_parts(part, kind)


def merged_lines(geometry):
    lines = list(iter_parts(geometry, "LineString"))
    return iter_parts(line_merge(union_all(lines)), "LineString")


def contact_arcs(boundary, partner_boundary, distance, split_distance, min_length):
    """Join close stretches across shallow gaps and trim the unseeded ends."""
    close_buffer = partner_boundary.buffer(distance)
    if split_distance == distance:
        return [arc for arc in merged_lines(boundary.intersection(close_buffer))
                if arc.length >= min_length]

    arcs = []
    for span in merged_lines(boundary.intersection(partner_boundary.buffer(split_distance))):
        close = list(merged_lines(span.intersection(close_buffer)))
        if not close or sum(arc.length for arc in close) < min_length:
            continue
        if len(close) == 1:
            arcs.append(close[0])
        elif span.is_ring:
            # Every gap on this closed perimeter qualifies for bridging.
            arcs.append(span)
        else:
            ends = [span.project(Point(arc.coords[index])) for arc in close for index in (0, -1)]
            arcs.append(substring(span, min(ends), max(ends)))
    return arcs


def contact_cone(cell, center, arc):
    if not cell.contains(center):
        return None
    xy = np.asarray(arc.coords)
    origin = np.asarray(center.coords[0])
    offsets = xy - origin
    cross = offsets[:-1, 0] * offsets[1:, 1] - offsets[:-1, 1] * offsets[1:, 0]
    # A reversal means a ray can hit the same arc more than once.
    if (cross > 1e-9).any() and (cross < -1e-9).any():
        return None
    cone = Polygon(xy if arc.is_ring else np.vstack([origin, xy]))
    if not cone.is_valid:
        cone = union_all(list(iter_parts(make_valid(cone), "Polygon")))
    if cone.is_empty or cone.difference(cell).area > 1e-9 * max(1, cone.area):
        return None
    return cone.intersection(cell)


def contact_side(cell_id, nucleus, arc, cone):
    """Pair the contact arc and nuclear edge along rays from the nuclear centroid."""
    center = nucleus.centroid
    if not nucleus.contains(center):
        return None

    origin = np.asarray(center.coords[0])
    outer = np.asarray(arc.coords)
    length = np.linalg.norm(outer - origin, axis=1).max() + 1
    arc_positions = [arc.project(Point(point)) for point in outer]
    arc_positions.extend([0.0, arc.length])
    for polygon in iter_parts(nucleus, "Polygon"):
        for boundary in (polygon.exterior, *polygon.interiors):
            for vertex in np.asarray(boundary.coords)[:-1]:
                offset = vertex - origin
                ray = LineString([origin, origin + offset / np.linalg.norm(offset) * length])
                hit = ray.intersection(arc)
                if hit.geom_type == "Point" and not hit.is_empty:
                    arc_positions.append(arc.project(hit))

    distances = np.array(sorted(arc_positions))
    distances = distances[np.r_[True, np.diff(distances) > 1e-8]]
    # Mid-rays detect an extra crossing even when it disappears at a vertex.
    samples = np.sort(np.r_[distances, (distances[1:] + distances[:-1]) / 2])
    outer_edge = np.array([arc.interpolate(distance).coords[0] for distance in samples])
    inner_edge = []
    for point in outer_edge:
        overlap = LineString([origin, point]).intersection(nucleus)
        if overlap.geom_type != "LineString" or overlap.is_empty:
            return None
        endpoints = np.array([overlap.coords[0], overlap.coords[-1]])
        distances = np.linalg.norm(endpoints - origin, axis=1)
        if distances.min() > 1e-8:
            return None
        inner_edge.append(endpoints[np.argmax(distances)])

    shell = cone.difference(nucleus)
    if shell.is_empty or shell.area == 0:
        return None
    return ContactSide(cell_id, np.asarray(inner_edge), outer_edge, shell, cone)


def find_contacts(cells, nuclei, labels, label_pairs, distance=2.0, split_distance=3.0, min_length=1.0):
    """Return paired regions and contact footprints grouped by cell and partner label."""
    cell_ids = sorted(cells)
    outlines = [union_all([part.boundary for part in iter_parts(cells[cell_id], "Polygon")])
                for cell_id in cell_ids]
    tree = STRtree(outlines)
    centers = {cell_id: nucleus.centroid for cell_id, nucleus in nuclei.items()}
    pairs = defaultdict(list)
    exclusions = defaultdict(list)
    for left, boundary in enumerate(outlines):
        for right in tree.query(boundary, predicate="dwithin", distance=distance):
            if right <= left:
                continue
            a, b = cell_ids[left], cell_ids[right]
            pair = frozenset((labels.get(a), labels.get(b)))
            if pair not in label_pairs:
                continue

            a_arcs = contact_arcs(boundary, outlines[right], distance, split_distance, min_length)
            b_arcs = contact_arcs(outlines[right], boundary, distance, split_distance, min_length)
            a_cones = [contact_cone(cells[a], centers[a], arc) if a in centers else None for arc in a_arcs]
            b_cones = [contact_cone(cells[b], centers[b], arc) if b in centers else None for arc in b_arcs]
            for cell_id, partner, cones in ((a, b, a_cones), (b, a, b_cones)):
                exclusions[cell_id, labels[partner]].extend(cone for cone in cones if cone is not None)
            # Pair disjoint arcs only when their opposite arc is unambiguous.
            matches = [(i, j) for i, arc_a in enumerate(a_arcs) for j, arc_b in enumerate(b_arcs)
                       if arc_a.distance(arc_b) <= distance]
            left_matches = np.bincount([i for i, _ in matches], minlength=len(a_arcs))
            right_matches = np.bincount([j for _, j in matches], minlength=len(b_arcs))
            for i, j in matches:
                if left_matches[i] == right_matches[j] == 1 and a_cones[i] is not None and b_cones[j] is not None:
                    side_a = contact_side(a, nuclei[a], a_arcs[i], a_cones[i])
                    side_b = contact_side(b, nuclei[b], b_arcs[j], b_cones[j])
                    if side_a is not None and side_b is not None:
                        pairs[pair].append((side_a, side_b))
    return pairs, exclusions


def radial_bands(side, count):
    inner = Polygon()
    for index in range(1, count + 1):
        if index == count:
            outer = side.cone
        else:
            edge = side.inner_edge + (side.outer_edge - side.inner_edge) * (index / count)
            swept = Polygon(np.vstack([side.inner_edge, edge[::-1]]))
            outer = make_valid(swept).intersection(side.cone).union(inner)
        yield outer.difference(inner)
        inner = outer


def scores(regions, coordinates, eligible_area, transcript_total):
    """Count a transcript on a shared band boundary in the inner band once."""
    coordinates = np.asarray(coordinates, dtype=float).reshape(-1, 2)
    for region in regions:
        if region.area <= 0 or transcript_total <= 0:
            yield np.nan
            continue
        hit = intersects_xy(region, coordinates[:, 0], coordinates[:, 1])
        yield (hit.sum() / transcript_total) / (region.area / eligible_area)
        coordinates = coordinates[~hit]
