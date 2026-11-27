"""Rigid rectangular payload model transported cooperatively by three AMRs."""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

from core.config import PayloadConfig, Vec2
from utils.utils import local_to_world, normalize_angle, obb_corners


class Payload:
    """Represents the single rigid rectangular payload with constant physical dimensions."""

    def __init__(
        self,
        x: float,
        y: float,
        heading: float = 0.0,
        config: PayloadConfig | None = None,
    ) -> None:
        self.config = config or PayloadConfig()
        # Constant rigid dimensions preserved throughout the entire simulation
        self._length = float(self.config.length)
        self._width = float(self.config.width)

        self.x = float(x)
        self.y = float(y)
        self.heading = normalize_angle(heading)
        self.linear_velocity = 0.0
        self.angular_velocity = 0.0
        self.trail: List[Vec2] = [(self.x, self.y)]

    @property
    def length(self) -> float:
        return self._length

    @property
    def width(self) -> float:
        return self._width

    @property
    def position(self) -> Vec2:
        return (self.x, self.y)

    def reset(self, x: float, y: float, heading: float = 0.0) -> None:
        self.x = float(x)
        self.y = float(y)
        self.heading = normalize_angle(heading)
        self.linear_velocity = 0.0
        self.angular_velocity = 0.0
        self.trail = [(self.x, self.y)]

    def get_corners(self) -> List[Vec2]:
        """Return the 4 world-space corners of the rectangular payload."""
        return obb_corners(self.position, self._length, self._width, self.heading)

    def get_attachment_points_world(self) -> List[Vec2]:
        """Return world-space coordinates of the 3 payload hitch points."""
        return [
            local_to_world(pt, self.position, self.heading)
            for pt in self.config.attachments
        ]

    def update_from_formation(
        self,
        robot_positions: Sequence[Vec2],
        local_offsets: Sequence[Vec2],
        leader_heading: float,
        dt: float,
        leader_pos: Vec2 | None = None,
        target_positions: Sequence[Vec2] | None = None,
    ) -> None:
        """Update rigid payload pose kinematically from the 3 supporting AMR positions.

        Couples the rigid payload cleanly to the physical AMR positions (reflecting
        real tracking dynamics) while strictly preserving its constant rectangular
        dimensions.
        """
        if not robot_positions:
            return

        if leader_pos is not None and target_positions is not None and len(target_positions) == len(robot_positions):
            n = float(len(robot_positions))
            err_x = sum(rp[0] - tp[0] for rp, tp in zip(robot_positions, target_positions)) / n
            err_y = sum(rp[1] - tp[1] for rp, tp in zip(robot_positions, target_positions)) / n
            target_x = leader_pos[0] + err_x
            target_y = leader_pos[1] + err_y
        else:
            c = math.cos(leader_heading)
            s = math.sin(leader_heading)
            sum_x = 0.0
            sum_y = 0.0
            for (rx, ry), (ox, oy) in zip(robot_positions, local_offsets):
                rot_ox = ox * c - oy * s
                rot_oy = ox * s + oy * c
                sum_x += rx - rot_ox
                sum_y += ry - rot_oy
            n = float(len(robot_positions))
            target_x = sum_x / n
            target_y = sum_y / n

        prev_x, prev_y, prev_h = self.x, self.y, self.heading
        blend = min(1.0, dt * 14.0) if dt > 0.0 else 1.0
        self.x += (target_x - self.x) * blend
        self.y += (target_y - self.y) * blend
        h_err = normalize_angle(leader_heading - self.heading)
        self.heading = normalize_angle(self.heading + h_err * blend)

        if dt > 1e-6:
            self.linear_velocity = math.hypot(self.x - prev_x, self.y - prev_y) / dt
            self.angular_velocity = normalize_angle(self.heading - prev_h) / dt

        if not self.trail or math.hypot(self.x - self.trail[-1][0], self.y - self.trail[-1][1]) >= 0.12:
            self.trail.append((self.x, self.y))
            if len(self.trail) > 600:
                self.trail.pop(0)
