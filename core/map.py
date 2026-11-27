"""2D environment map, occupancy grid, collision checking, and geometric queries."""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

from core.config import MapScenario, Rect, Vec2, build_default_scenarios
from utils.utils import (
    clamp,
    obb_intersects_aabb,
    point_to_aabb_distance,
    ray_aabb_intersection,
)


class EnvironmentMap:
    """Manages walls, static obstacles, occupancy grid, and collision queries."""

    def __init__(
        self,
        scenario: Optional[MapScenario] = None,
        inflation_radius: float = 0.58,
    ) -> None:
        scenarios = build_default_scenarios()
        self.scenario = scenario or scenarios["industrial_bulkhead"]
        self.world_width = self.scenario.world_width
        self.world_height = self.scenario.world_height
        self.resolution = self.scenario.grid_resolution
        self.inflation_radius = inflation_radius

        self.start = self.scenario.start
        self.goal = self.scenario.goal
        self.walls: List[Rect] = list(self.scenario.walls)
        self.obstacles: List[Rect] = list(self.scenario.obstacles)
        self.all_solids: List[Rect] = self.walls + self.obstacles
        self.narrow_zones: List[Rect] = list(self.scenario.narrow_zones)

        self.cols = int(round(self.world_width / self.resolution))
        self.rows = int(round(self.world_height / self.resolution))
        self.grid: List[List[int]] = []
        self.inflated_grid: List[List[int]] = []
        self.map = self.inflated_grid  # Alias for starter-code compatibility
        self._build_occupancy_grids()

    def _build_occupancy_grids(self) -> None:
        """Rasterize walls and static obstacles into raw and inflated occupancy grids."""
        self.grid = [[0 for _ in range(self.cols)] for _ in range(self.rows)]
        self.inflated_grid = [[0 for _ in range(self.cols)] for _ in range(self.rows)]

        for r in range(self.rows):
            cy = (r + 0.5) * self.resolution
            for c in range(self.cols):
                cx = (c + 0.5) * self.resolution
                min_dist = self.distance_to_nearest_obstacle((cx, cy))
                if min_dist <= 0.0:
                    self.grid[r][c] = 1
                    self.inflated_grid[r][c] = 1
                elif min_dist < self.inflation_radius:
                    self.inflated_grid[r][c] = 1

        self.map = self.inflated_grid

    def world_to_grid(self, pos: Vec2) -> Tuple[int, int]:
        """Convert world meters (x, y) into occupancy grid indices (row, col)."""
        c = int(clamp(math.floor(pos[0] / self.resolution), 0, self.cols - 1))
        r = int(clamp(math.floor(pos[1] / self.resolution), 0, self.rows - 1))
        return (r, c)

    def grid_to_world(self, row: int, col: int) -> Vec2:
        """Convert occupancy grid indices (row, col) into cell-center world meters."""
        return ((col + 0.5) * self.resolution, (row + 0.5) * self.resolution)

    def is_cell_free(self, row: int, col: int, inflated: bool = True) -> bool:
        """Check whether a grid cell is within bounds and obstacle-free."""
        if row < 0 or row >= self.rows or col < 0 or col >= self.cols:
            return False
        target = self.inflated_grid if inflated else self.grid
        return target[row][col] == 0

    def is_segment_free(self, p1: Vec2, p2: Vec2, clearance: Optional[float] = None) -> bool:
        """Check whether a line segment maintains at least clearance meters from all solids."""
        req = self.inflation_radius if clearance is None else clearance
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        length = math.hypot(dx, dy)
        steps = max(2, int(math.ceil(length / (self.resolution * 0.45))))
        for i in range(steps + 1):
            u = i / steps
            pt = (p1[0] + dx * u, p1[1] + dy * u)
            if self.distance_to_nearest_obstacle(pt) < req:
                return False
        return True

    def distance_to_nearest_obstacle(self, point: Vec2) -> float:
        """Return shortest distance from a world point to any wall or static obstacle."""
        best = float("inf")
        for rect in self.all_solids:
            d = point_to_aabb_distance(point, rect)
            if d < best:
                best = d
                if best == 0.0:
                    return 0.0
        return best

    def raycast(self, origin: Vec2, angle_rad: float, max_range: float) -> Tuple[float, Vec2]:
        """Cast a ray from origin in direction angle_rad and return (distance, hit_point)."""
        dx = math.cos(angle_rad)
        dy = math.sin(angle_rad)
        best = max_range
        for rect in self.all_solids:
            d = ray_aabb_intersection(origin, (dx, dy), rect, best)
            if d < best:
                best = d
        hit = (origin[0] + dx * best, origin[1] + dy * best)
        return (best, hit)

    def measure_corridor_width(self, point: Vec2, heading_rad: float, max_side_range: float = 4.0) -> Tuple[float, float, float]:
        """Measure lateral clearance left, right, and total corridor width at a point."""
        left_dist, _ = self.raycast(point, heading_rad + math.pi * 0.5, max_side_range)
        right_dist, _ = self.raycast(point, heading_rad - math.pi * 0.5, max_side_range)
        return (left_dist, right_dist, left_dist + right_dist)

    def check_obb_collision(
        self,
        center: Vec2,
        length: float,
        width: float,
        heading_rad: float,
        margin: float = 0.0,
    ) -> bool:
        """Return True if an Oriented Bounding Box collides with any wall or obstacle."""
        for rect in self.all_solids:
            if obb_intersects_aabb(center, length, width, heading_rad, rect, margin):
                return True
        return False

    def is_inside_narrow_zone(self, point: Vec2) -> bool:
        """Check if point lies inside one of the predefined narrow-passage zones."""
        px, py = point
        for rx, ry, rw, rh in self.narrow_zones:
            if rx <= px <= rx + rw and ry <= py <= ry + rh:
                return True
        return False


# Alias preserved for starter-code interface consistency
Maps = EnvironmentMap
