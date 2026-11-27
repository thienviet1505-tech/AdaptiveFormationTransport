"""Mathematical, coordinate transformation, and collision geometry helpers.

Designed to work with pure Python math so core algorithms and automated tests
run reliably even in headless environments, while remaining compatible with
NumPy arrays when NumPy is installed.
"""

from __future__ import annotations

import math
from typing import Iterable, List, Sequence, Tuple

Vec2 = Tuple[float, float]
Rect = Tuple[float, float, float, float]  # (x, y, width, height)


def clamp(value: float, min_val: float, max_val: float) -> float:
    """Clamp value into the closed interval [min_val, max_val]."""
    if value < min_val:
        return min_val
    if value > max_val:
        return max_val
    return value


def lerp(a: float, b: float, t: float) -> float:
    """Linearly interpolate between a and b by t."""
    return a + (b - a) * t


def smoothstep(t: float) -> float:
    """Cubic Hermite smoothstep easing on [0, 1]."""
    u = clamp(t, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def normalize_angle(angle_rad: float) -> float:
    """Wrap an angle in radians to the range (-pi, pi]."""
    res = (angle_rad + math.pi) % (2.0 * math.pi) - math.pi
    if res <= -math.pi + 1e-12:
        return math.pi
    return res


def distance(p1: Vec2, p2: Vec2) -> float:
    """Euclidean distance between two 2D points."""
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def rotation_matrix_2d(angle_rad: float) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Return a 2x2 counterclockwise rotation matrix for angle_rad."""
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return ((c, -s), (s, c))


def rotate_point(point: Vec2, angle_rad: float) -> Vec2:
    """Rotate a 2D point around the origin by angle_rad."""
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return (point[0] * c - point[1] * s, point[0] * s + point[1] * c)


def local_to_world(local_pt: Vec2, origin: Vec2, heading_rad: float) -> Vec2:
    """Transform a point from a local frame (origin, heading_rad) to world coordinates."""
    rx, ry = rotate_point(local_pt, heading_rad)
    return (origin[0] + rx, origin[1] + ry)


def world_to_local(world_pt: Vec2, origin: Vec2, heading_rad: float) -> Vec2:
    """Transform a world point into a local frame (origin, heading_rad)."""
    dx = world_pt[0] - origin[0]
    dy = world_pt[1] - origin[1]
    c = math.cos(heading_rad)
    s = math.sin(heading_rad)
    return (dx * c + dy * s, -dx * s + dy * c)


def transformationMatrix2d(
    scale: Vec2 = (1.0, 1.0),
    rotation_deg: float = 0.0,
    translation: Vec2 = (0.0, 0.0),
) -> List[List[float]]:
    """Create a 3x3 2D homogeneous transformation matrix (Scale -> Rotate -> Translate).

    Retains signature compatibility with the starter utilities.
    """
    sx, sy = scale
    tx, ty = translation
    theta = math.radians(rotation_deg)
    c = math.cos(theta)
    s = math.sin(theta)
    return [
        [c * sx, -s * sy, tx],
        [s * sx, c * sy, ty],
        [0.0, 0.0, 1.0],
    ]


def apply_transformation(
    points: Sequence[Sequence[float]],
    matrix: Sequence[Sequence[float]],
) -> List[Vec2]:
    """Apply a 3x3 homogeneous transformation matrix to a sequence of 2D points."""
    m00, m01, m02 = matrix[0][0], matrix[0][1], matrix[0][2]
    m10, m11, m12 = matrix[1][0], matrix[1][1], matrix[1][2]
    result: List[Vec2] = []
    for pt in points:
        x, y = float(pt[0]), float(pt[1])
        result.append((m00 * x + m01 * y + m02, m10 * x + m11 * y + m12))
    return result


def turn2pixel(
    grid_map: Sequence[Sequence[int]],
    height: float,
    width: float,
    row_position: float,
    col_position: float,
) -> Vec2:
    """Convert grid (row, col) coordinates into Pygame pixel coordinates."""
    row_segment = max(1, len(grid_map) - 1)
    col_segment = max(1, len(grid_map[0]) - 1)
    row_distance = height / row_segment
    col_distance = width / col_segment
    x_pixel = col_position * col_distance
    y_pixel = height - row_position * row_distance
    return (x_pixel, y_pixel)


def turn2node(
    grid_map: Sequence[Sequence[int]],
    width: float,
    height: float,
    x_pixel: float,
    y_pixel: float,
) -> Tuple[int, int]:
    """Convert Pygame pixel coordinates into grid (row, col) indices."""
    row_segment = max(1, len(grid_map) - 1)
    col_segment = max(1, len(grid_map[0]) - 1)
    row_distance = height / row_segment
    col_distance = width / col_segment
    row_pos = round((height - y_pixel) / row_distance)
    col_pos = round(x_pixel / col_distance)
    return (row_pos, col_pos)


def obb_corners(center: Vec2, length: float, width: float, heading_rad: float) -> List[Vec2]:
    """Return the 4 world-space corners of an Oriented Bounding Box (OBB)."""
    hl = length * 0.5
    hw = width * 0.5
    local = [(hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw)]
    return [local_to_world(p, center, heading_rad) for p in local]


def aabb_corners(rect: Rect) -> List[Vec2]:
    """Return the 4 corners of an axis-aligned rectangle (x, y, w, h)."""
    x, y, w, h = rect
    return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]


def _polygon_axes(corners: Sequence[Vec2]) -> List[Vec2]:
    axes: List[Vec2] = []
    n = len(corners)
    for i in range(n):
        p1 = corners[i]
        p2 = corners[(i + 1) % n]
        edge_x = p2[0] - p1[0]
        edge_y = p2[1] - p1[1]
        length = math.hypot(edge_x, edge_y)
        if length > 1e-9:
            axes.append((-edge_y / length, edge_x / length))
    return axes


def _project_polygon(corners: Sequence[Vec2], axis: Vec2) -> Tuple[float, float]:
    ax, ay = axis
    dots = [p[0] * ax + p[1] * ay for p in corners]
    return (min(dots), max(dots))


def polygons_intersect_sat(poly_a: Sequence[Vec2], poly_b: Sequence[Vec2], margin: float = 0.0) -> bool:
    """Separating Axis Theorem (SAT) intersection test for two convex polygons."""
    axes = _polygon_axes(poly_a) + _polygon_axes(poly_b)
    for axis in axes:
        min_a, max_a = _project_polygon(poly_a, axis)
        min_b, max_b = _project_polygon(poly_b, axis)
        if max_a + margin < min_b or max_b + margin < min_a:
            return False
    return True


def obb_intersects_aabb(
    center: Vec2,
    length: float,
    width: float,
    heading_rad: float,
    rect: Rect,
    margin: float = 0.0,
) -> bool:
    """Check whether an OBB intersects an axis-aligned rectangle using SAT."""
    # Quick bounding-circle rejection
    rx, ry, rw, rh = rect
    half_diag = 0.5 * math.hypot(length, width) + margin
    nearest_x = clamp(center[0], rx, rx + rw)
    nearest_y = clamp(center[1], ry, ry + rh)
    if math.hypot(center[0] - nearest_x, center[1] - nearest_y) > half_diag:
        return False
    return polygons_intersect_sat(obb_corners(center, length, width, heading_rad), aabb_corners(rect), margin)


def obb_intersects_obb(
    center_a: Vec2,
    length_a: float,
    width_a: float,
    heading_a: float,
    center_b: Vec2,
    length_b: float,
    width_b: float,
    heading_b: float,
    margin: float = 0.0,
) -> bool:
    """Check whether two OBBs intersect using SAT."""
    max_r = 0.5 * math.hypot(length_a, width_a) + 0.5 * math.hypot(length_b, width_b) + margin
    if distance(center_a, center_b) > max_r:
        return False
    return polygons_intersect_sat(
        obb_corners(center_a, length_a, width_a, heading_a),
        obb_corners(center_b, length_b, width_b, heading_b),
        margin,
    )


def point_to_aabb_distance(point: Vec2, rect: Rect) -> float:
    """Shortest Euclidean distance from a point to an AABB (0 if inside)."""
    rx, ry, rw, rh = rect
    dx = max(rx - point[0], 0.0, point[0] - (rx + rw))
    dy = max(ry - point[1], 0.0, point[1] - (ry + rh))
    return math.hypot(dx, dy)


def ray_aabb_intersection(origin: Vec2, direction: Vec2, rect: Rect, max_range: float) -> float:
    """Compute distance from ray origin along unit direction to an AABB, or max_range if no hit."""
    ox, oy = origin
    dx, dy = direction
    rx, ry, rw, rh = rect
    min_x, max_x = rx, rx + rw
    min_y, max_y = ry, ry + rh

    tmin = 0.0
    tmax = max_range

    if abs(dx) < 1e-9:
        if ox < min_x or ox > max_x:
            return max_range
    else:
        inv_d = 1.0 / dx
        t1 = (min_x - ox) * inv_d
        t2 = (max_x - ox) * inv_d
        if t1 > t2:
            t1, t2 = t2, t1
        tmin = max(tmin, t1)
        tmax = min(tmax, t2)
        if tmin > tmax:
            return max_range

    if abs(dy) < 1e-9:
        if oy < min_y or oy > max_y:
            return max_range
    else:
        inv_d = 1.0 / dy
        t1 = (min_y - oy) * inv_d
        t2 = (max_y - oy) * inv_d
        if t1 > t2:
            t1, t2 = t2, t1
        tmin = max(tmin, t1)
        tmax = min(tmax, t2)
        if tmin > tmax:
            return max_range

    return tmin if 0.0 <= tmin <= max_range else max_range


def smooth_path(
    waypoints: Sequence[Vec2],
    weight_data: float = 0.35,
    weight_smooth: float = 0.25,
    iterations: int = 30,
    resample_step: float = 0.20,
) -> List[Vec2]:
    """Resample and iteratively smooth a polyline path while keeping endpoints fixed."""
    if len(waypoints) <= 2:
        return list(waypoints)

    # First resample along segments for uniform spacing
    dense: List[Vec2] = [waypoints[0]]
    for i in range(len(waypoints) - 1):
        p0 = waypoints[i]
        p1 = waypoints[i + 1]
        seg_len = distance(p0, p1)
        steps = max(1, int(math.ceil(seg_len / resample_step)))
        for s in range(1, steps + 1):
            u = s / steps
            dense.append((lerp(p0[0], p1[0], u), lerp(p0[1], p1[1], u)))

    # Gradient-descent smoothing with fixed endpoints
    pts = [list(p) for p in dense]
    orig = [list(p) for p in dense]
    n = len(pts)
    for _ in range(iterations):
        for i in range(1, n - 1):
            for c in (0, 1):
                pts[i][c] += weight_data * (orig[i][c] - pts[i][c])
                pts[i][c] += weight_smooth * (pts[i - 1][c] + pts[i + 1][c] - 2.0 * pts[i][c])

    return [(p[0], p[1]) for p in pts]


def polyline_arclengths(points: Sequence[Vec2]) -> List[float]:
    """Cumulative arc-length at each vertex of a polyline."""
    if not points:
        return []
    lengths = [0.0]
    total = 0.0
    for i in range(1, len(points)):
        total += distance(points[i - 1], points[i])
        lengths.append(total)
    return lengths


def sample_polyline(points: Sequence[Vec2], arclengths: Sequence[float], s: float) -> Tuple[Vec2, float]:
    """Sample position and tangent heading (radians) at arc-length s along a polyline."""
    if not points:
        return ((0.0, 0.0), 0.0)
    if len(points) == 1:
        return (points[0], 0.0)

    total = arclengths[-1]
    if s <= 0.0:
        dx = points[1][0] - points[0][0]
        dy = points[1][1] - points[0][1]
        return (points[0], math.atan2(dy, dx))
    if s >= total:
        dx = points[-1][0] - points[-2][0]
        dy = points[-1][1] - points[-2][1]
        return (points[-1], math.atan2(dy, dx))

    # Binary search segment
    lo, hi = 0, len(arclengths) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if arclengths[mid] <= s:
            lo = mid
        else:
            hi = mid

    s0 = arclengths[lo]
    s1 = arclengths[hi]
    seg = max(1e-9, s1 - s0)
    u = (s - s0) / seg
    p0, p1 = points[lo], points[hi]
    pos = (lerp(p0[0], p1[0], u), lerp(p0[1], p1[1], u))
    heading = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
    return (pos, heading)
