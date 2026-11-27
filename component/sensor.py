"""Idealized environmental sensing for obstacle proximity and narrow-passage detection."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

from core.config import Vec2
from core.map import EnvironmentMap
from utils.utils import sample_polyline


@dataclass
class RayReading:
    angle_rad: float
    distance: float
    hit_point: Vec2
    hit_obstacle: bool


@dataclass
class SensorSnapshot:
    min_obstacle_distance: float = float("inf")
    rays: List[RayReading] = field(default_factory=list)
    obstacle_detected: bool = False


@dataclass
class CorridorScan:
    current_width: float = 8.0
    min_forward_width: float = 8.0
    min_rear_width: float = 8.0
    min_forward_clearance: float = 4.0
    narrow_ahead: bool = False
    narrow_behind: bool = False
    scan_points: List[Tuple[Vec2, Vec2, Vec2]] = field(default_factory=list)


class Sensors:
    """Provides simulated range-finding, obstacle detection, and corridor width sensing."""

    def __init__(
        self,
        position: Vec2 = (0.0, 0.0),
        max_range: float = 4.2,
        num_rays: int = 12,
        warning_distance: float = 1.1,
    ) -> None:
        self.pos: Vec2 = (float(position[0]), float(position[1]))
        self.max_range = float(max_range)
        self.num_rays = max(4, int(num_rays))
        self.warning_distance = float(warning_distance)
        self.last_snapshot = SensorSnapshot()

    def setPos(self, position: Sequence[float]) -> None:
        """Update global sensor position (preserves starter method name)."""
        self.pos = (float(position[0]), float(position[1]))

    def scan_environment(self, env_map: EnvironmentMap, heading_rad: float) -> SensorSnapshot:
        """Cast radial rays around the robot to measure obstacle proximity."""
        rays: List[RayReading] = []
        min_dist = self.max_range
        step = (2.0 * math.pi) / self.num_rays

        for i in range(self.num_rays):
            angle = heading_rad + i * step
            dist, hit = env_map.raycast(self.pos, angle, self.max_range)
            hit_obs = dist < (self.max_range - 1e-3)
            rays.append(RayReading(angle_rad=angle, distance=dist, hit_point=hit, hit_obstacle=hit_obs))
            if dist < min_dist:
                min_dist = dist

        exact_dist = env_map.distance_to_nearest_obstacle(self.pos)
        min_dist = min(min_dist, exact_dist)
        self.last_snapshot = SensorSnapshot(
            min_obstacle_distance=min_dist,
            rays=rays,
            obstacle_detected=(min_dist < self.warning_distance),
        )
        return self.last_snapshot

    @staticmethod
    def scan_corridor_along_path(
        env_map: EnvironmentMap,
        path: Sequence[Vec2],
        arclengths: Sequence[float],
        leader_s: float,
        lookahead_dist: float,
        rear_clear_dist: float,
        narrow_enter_width: float,
        narrow_exit_width: float,
    ) -> CorridorScan:
        """Scan lateral corridor widths ahead of and behind the Virtual Leader along the path."""
        if not path or not arclengths:
            return CorridorScan()

        total_len = arclengths[-1]
        cur_pos, cur_heading = sample_polyline(path, arclengths, leader_s)
        _, _, cur_width = env_map.measure_corridor_width(cur_pos, cur_heading, max_side_range=4.0)

        # Forward lookahead scan: triggers early formation contraction before narrow gates
        min_fwd_width = cur_width
        min_fwd_clearance = env_map.distance_to_nearest_obstacle(cur_pos)
        scan_points: List[Tuple[Vec2, Vec2, Vec2]] = []

        fwd_end = min(total_len, leader_s + lookahead_dist)
        s = leader_s
        while s <= fwd_end + 1e-6:
            pt, hd = sample_polyline(path, arclengths, min(s, total_len))
            left_d, right_d, width = env_map.measure_corridor_width(pt, hd, max_side_range=4.0)
            obs_d = env_map.distance_to_nearest_obstacle(pt)
            if width < min_fwd_width:
                min_fwd_width = width
            if obs_d < min_fwd_clearance:
                min_fwd_clearance = obs_d

            if abs(s - leader_s) < 1e-6 or abs(s - fwd_end) < 0.30 or width < narrow_enter_width:
                lx = pt[0] + math.cos(hd + math.pi * 0.5) * min(left_d, 2.2)
                ly = pt[1] + math.sin(hd + math.pi * 0.5) * min(left_d, 2.2)
                rx = pt[0] + math.cos(hd - math.pi * 0.5) * min(right_d, 2.2)
                ry = pt[1] + math.sin(hd - math.pi * 0.5) * min(right_d, 2.2)
                scan_points.append((pt, (lx, ly), (rx, ry)))

            s += 0.30

        # Rear scan: ensures trailing AMR-3 has fully cleared the narrow passage before widening
        min_rear_width = cur_width
        rear_start = max(0.0, leader_s - rear_clear_dist)
        s = rear_start
        while s <= min(total_len, leader_s + 0.5) + 1e-6:
            pt, hd = sample_polyline(path, arclengths, min(s, total_len))
            _, _, width = env_map.measure_corridor_width(pt, hd, max_side_range=4.0)
            if width < min_rear_width:
                min_rear_width = width
            s += 0.30

        narrow_ahead = (min_fwd_width < narrow_enter_width) or (min_fwd_clearance < 1.24)
        narrow_behind = (min_rear_width < narrow_exit_width)

        return CorridorScan(
            current_width=cur_width,
            min_forward_width=min_fwd_width,
            min_rear_width=min_rear_width,
            min_forward_clearance=min_fwd_clearance,
            narrow_ahead=narrow_ahead,
            narrow_behind=narrow_behind,
            scan_points=scan_points,
        )
