"""Robot motion actuator model with velocity and acceleration saturation."""

from __future__ import annotations

from typing import Tuple

from core.config import RobotConfig
from utils.utils import clamp


class Actuators:
    """Differential-drive motion actuator enforcing linear/angular kinematic limits."""

    def __init__(self, config: RobotConfig | None = None) -> None:
        self.config = config or RobotConfig()
        self.current_v = 0.0
        self.current_omega = 0.0
        self.last_cmd_v = 0.0
        self.last_cmd_omega = 0.0

    def reset(self) -> None:
        self.current_v = 0.0
        self.current_omega = 0.0
        self.last_cmd_v = 0.0
        self.last_cmd_omega = 0.0

    def apply(self, target_v: float, target_omega: float, dt: float) -> Tuple[float, float]:
        """Apply velocity and acceleration limits to commanded (v, omega)."""
        self.last_cmd_v = target_v
        self.last_cmd_omega = target_omega

        clamped_v = clamp(target_v, self.config.min_linear_vel, self.config.max_linear_vel)
        clamped_omega = clamp(target_omega, -self.config.max_angular_vel, self.config.max_angular_vel)

        if dt <= 1e-6:
            self.current_v = clamped_v
            self.current_omega = clamped_omega
            return (self.current_v, self.current_omega)

        max_dv = self.config.max_linear_accel * dt
        max_dw = self.config.max_angular_accel * dt

        dv = clamp(clamped_v - self.current_v, -max_dv, max_dv)
        dw = clamp(clamped_omega - self.current_omega, -max_dw, max_dw)

        self.current_v = clamp(
            self.current_v + dv,
            self.config.min_linear_vel,
            self.config.max_linear_vel,
        )
        self.current_omega = clamp(
            self.current_omega + dw,
            -self.config.max_angular_vel,
            self.config.max_angular_vel,
        )
        return (self.current_v, self.current_omega)
