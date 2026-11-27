"""Autonomous Mobile Robot (AMR) entity model for Project 05."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

from component.actuator import Actuators
from component.sensor import SensorSnapshot, Sensors
from core.config import RobotConfig, Vec2
from core.map import EnvironmentMap
from utils.utils import normalize_angle, obb_corners


class AMR:
    """Represents one differential-drive AMR robot with actuator and sensor interfaces."""

    def __init__(
        self,
        robot_id: str,
        role: str,
        x: float,
        y: float,
        heading: float = 0.0,
        color: Tuple[int, int, int] = (2, 132, 199),
        config: Optional[RobotConfig] = None,
        sensor_range: float = 4.2,
        sensor_rays: int = 12,
    ) -> None:
        self.robot_id = robot_id
        self.role = role
        self.config = config or RobotConfig()
        self.length = self.config.length
        self.width = self.config.width
        self.color = color

        self.x = float(x)
        self.y = float(y)
        self.heading = normalize_angle(heading)
        self.linear_velocity = 0.0
        self.angular_velocity = 0.0

        self.target_pos: Vec2 = (self.x, self.y)
        self.tracking_error = 0.0
        self.path_points: List[Vec2] = [(self.x, self.y)]

        self.actuator = Actuators(self.config)
        self.sensor = Sensors(position=(self.x, self.y), max_range=sensor_range, num_rays=sensor_rays)
        self.last_sensor = SensorSnapshot()

    @property
    def position(self) -> Vec2:
        return (self.x, self.y)

    @property
    def pose(self) -> Tuple[float, float, float]:
        return (self.x, self.y, self.heading)

    def reset(self, x: float, y: float, heading: float = 0.0) -> None:
        self.x = float(x)
        self.y = float(y)
        self.heading = normalize_angle(heading)
        self.linear_velocity = 0.0
        self.angular_velocity = 0.0
        self.target_pos = (self.x, self.y)
        self.tracking_error = 0.0
        self.path_points = [(self.x, self.y)]
        self.actuator.reset()
        self.sensor.setPos((self.x, self.y))

    def sense(self, env_map: EnvironmentMap) -> SensorSnapshot:
        """Update robot sensor position and acquire simulated obstacle readings."""
        self.sensor.setPos((self.x, self.y))
        self.last_sensor = self.sensor.scan_environment(env_map, self.heading)
        return self.last_sensor

    def update(self, cmd_v: float, cmd_omega: float, dt: float) -> None:
        """Apply actuator constraints and integrate unicycle kinematics."""
        v, omega = self.actuator.apply(cmd_v, cmd_omega, dt)
        self.linear_velocity = v
        self.angular_velocity = omega

        # Midpoint integration for higher kinematic accuracy during turns
        mid_heading = self.heading + 0.5 * omega * dt
        self.x += v * math.cos(mid_heading) * dt
        self.y += v * math.sin(mid_heading) * dt
        self.heading = normalize_angle(self.heading + omega * dt)

        if not self.path_points or math.hypot(
            self.x - self.path_points[-1][0],
            self.y - self.path_points[-1][1],
        ) >= 0.10:
            self.path_points.append((self.x, self.y))
            if len(self.path_points) > 600:
                self.path_points.pop(0)

    def get_corners(self) -> List[Vec2]:
        """Return the 4 world-space corners of the AMR footprint."""
        return obb_corners((self.x, self.y), self.length, self.width, self.heading)


# Alias preserved for starter-code compatibility
Amrs = AMR
