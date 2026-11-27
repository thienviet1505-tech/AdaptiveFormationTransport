"""Centralized configuration for the 3-AMR cooperative payload simulation.

All physical dimensions are in meters, angles in radians, and time in seconds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

Vec2 = Tuple[float, float]
Rect = Tuple[float, float, float, float]  # (x, y, width, height)


@dataclass(frozen=True)
class RobotConfig:
    length: float = 0.62
    width: float = 0.48
    max_linear_vel: float = 1.75
    min_linear_vel: float = -0.65
    max_angular_vel: float = 3.40
    max_linear_accel: float = 2.80
    max_angular_accel: float = 7.20
    wheelbase: float = 0.42


@dataclass(frozen=True)
class PayloadConfig:
    """Rigid rectangular payload dimensions (kept constant throughout simulation)."""

    length: float = 1.60
    width: float = 0.72
    # Attachment points on the payload perimeter in payload-local coordinates
    attachments: Tuple[Vec2, Vec2, Vec2] = (
        (0.80, 0.00),   # Front hitch -> AMR-1
        (-0.80, 0.36),  # Rear-left hitch -> AMR-2
        (-0.80, -0.36), # Rear-right hitch -> AMR-3
    )


@dataclass(frozen=True)
class FormationConfig:
    """Virtual Leader-Follower offsets in the Virtual Leader frame.

    Wide Formation:
      AMR-1 pulls at the front nose (+1.20, 0.00).
      AMR-2 and AMR-3 flank the rear corners (-0.85, +0.92) and (-0.85, -0.92),
      giving high lateral stability (total span ~2.36 m) with zero payload overlap.

    Narrow Formation:
      AMR-1 pulls at the front (+1.22, 0.00).
      AMR-2 and AMR-3 fold inline behind the payload (-1.24, 0.00) and (-2.12, 0.00),
      reducing total lateral span to 0.72 m (payload width) so the fleet passes
      cleanly through 1.90 m narrow passages with >0.55 m clearance per side.
    """

    wide_offsets: Tuple[Vec2, Vec2, Vec2] = (
        (1.20, 0.00),
        (-0.85, 0.92),
        (-0.85, -0.92),
    )
    narrow_offsets: Tuple[Vec2, Vec2, Vec2] = (
        (1.22, 0.00),
        (-1.24, 0.00),
        (-2.12, 0.00),
    )
    transition_duration: float = 2.60
    leader_speed_wide: float = 1.15
    leader_speed_narrow: float = 1.05
    leader_speed_transition: float = 0.68
    narrow_enter_width: float = 2.75
    narrow_exit_width: float = 3.05
    lookahead_distance: float = 3.10
    rear_clear_distance: float = 2.75


@dataclass(frozen=True)
class PIDConfig:
    kp_pos: float = 2.60
    ki_pos: float = 0.12
    kd_pos: float = 0.18
    kp_heading: float = 3.80
    ki_heading: float = 0.08
    kd_heading: float = 0.22
    integral_limit: float = 0.60


@dataclass(frozen=True)
class MapScenario:
    key: str
    name: str
    description: str
    world_width: float
    world_height: float
    grid_resolution: float
    start: Tuple[float, float, float]  # (x, y, heading_rad)
    goal: Vec2
    walls: List[Rect]
    obstacles: List[Rect]
    narrow_zones: List[Rect]  # Highlighted geometric bottleneck zones


def build_default_scenarios() -> Dict[str, MapScenario]:
    """Return predefined 2D industrial warehouse scenarios."""
    w, h, t = 24.0, 14.0, 0.40
    boundary = [
        (0.0, 0.0, w, t),          # Bottom wall
        (0.0, h - t, w, t),        # Top wall
        (0.0, 0.0, t, h),          # Left wall
        (w - t, 0.0, t, h),        # Right wall
    ]

    # Scenario 1: Industrial Bulkhead (Wide -> Obstacle -> Narrow Gate -> Wide -> Obstacle -> Goal)
    scenario_bulkhead = MapScenario(
        key="industrial_bulkhead",
        name="Industrial Bulkhead",
        description="Single 1.90 m structural bulkhead passage between wide loading and delivery halls.",
        world_width=w,
        world_height=h,
        grid_resolution=0.25,
        start=(2.6, 2.8, 0.0),
        goal=(21.2, 11.1),
        walls=list(boundary),
        obstacles=[
            # Left hall lower storage rack (forces wide-formation ascent)
            (5.0, 0.4, 1.5, 3.6),
            # Left hall upper staging rack
            (1.6, 10.1, 4.4, 1.5),
            # Central bulkhead lower wall (leaves 1.90 m clear passage: y in [5.85, 7.75])
            (9.6, 0.4, 3.4, 5.45),
            # Central bulkhead upper wall
            (9.6, 7.75, 3.4, 5.85),
            # Right hall workcell island (navigated in Wide Formation after expansion)
            (18.1, 4.2, 1.8, 3.3),
            # Block just past the passage exit, on the original straight route (formation must route around it)
            (15.2, 6.2, 1.6, 1.6),
        ],
        narrow_zones=[
            (9.6, 5.85, 3.4, 1.90),
        ],
    )

    # Scenario 2: Dual Bottleneck Course (Two narrow passages separated by a wide courtyard)
    scenario_dual = MapScenario(
        key="dual_bottleneck",
        name="Dual Bottleneck Course",
        description="Two consecutive 1.90 m narrow passages separated by an open central courtyard.",
        world_width=w,
        world_height=h,
        grid_resolution=0.25,
        start=(2.5, 4.0, 0.0),
        goal=(21.5, 9.8),
        walls=list(boundary),
        obstacles=[
            # First bulkhead: passage at y in [3.05, 4.95] (width 1.90 m)
            (6.4, 0.4, 2.8, 2.65),
            (6.4, 4.95, 2.8, 8.65),
            # Second bulkhead: passage at y in [8.85, 10.75] (width 1.90 m)
            (14.8, 0.4, 2.8, 8.45),
            (14.8, 10.75, 2.8, 2.85),
        ],
        narrow_zones=[
            (6.4, 3.05, 2.8, 1.90),
            (14.8, 8.85, 2.8, 1.90),
        ],
    )

    return {
        scenario_bulkhead.key: scenario_bulkhead,
        scenario_dual.key: scenario_dual,
    }


@dataclass
class SimulationConfig:
    robot: RobotConfig = field(default_factory=RobotConfig)
    payload: PayloadConfig = field(default_factory=PayloadConfig)
    formation: FormationConfig = field(default_factory=FormationConfig)
    pid: PIDConfig = field(default_factory=PIDConfig)
    dt: float = 1.0 / 60.0
    screen_width: int = 1360
    screen_height: int = 760
    goal_tolerance: float = 0.22
    planning_inflation: float = 0.58
    sensor_range: float = 4.20
    sensor_rays: int = 12
    default_scenario: str = "industrial_bulkhead"
