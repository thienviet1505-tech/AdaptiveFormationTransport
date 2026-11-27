"""Main planning and control algorithms for Project 05.

Implements four integrated, logically separated algorithms:
1. AStarPlanner: 8-connected clearance-aware A* path planning + smoothing.
2. FormationFSM: Finite State Machine managing Wide / Transition / Narrow / Goal states.
3. VirtualLeaderFollower: Shared payload path tracking + collision-free adaptive offsets.
4. PIDController: Decoupled longitudinal and heading PID motion control.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

from component.sensor import CorridorScan, Sensors
from core.config import FormationConfig, PIDConfig, SimulationConfig, Vec2
from core.map import EnvironmentMap
from utils.utils import (
    clamp,
    distance,
    local_to_world,
    normalize_angle,
    polyline_arclengths,
    sample_polyline,
    smooth_path,
    smoothstep,
)


class FormationState(Enum):
    WIDE_FORMATION = "WIDE_FORMATION"
    TRANSITION_TO_NARROW = "TRANSITION_TO_NARROW"
    NARROW_FORMATION = "NARROW_FORMATION"
    TRANSITION_TO_WIDE = "TRANSITION_TO_WIDE"
    GOAL_REACHED = "GOAL_REACHED"


class PIDController:
    """Discrete-time PID controller with anti-windup and derivative filtering."""

    def __init__(
        self,
        kp: float,
        ki: float,
        kd: float,
        integral_limit: float = 0.6,
        output_limit: Optional[float] = None,
    ) -> None:
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.integral_limit = float(integral_limit)
        self.output_limit = output_limit
        self._integral = 0.0
        self._prev_error = 0.0
        self._filtered_deriv = 0.0
        self._initialized = False

    def reset(self) -> None:
        self._integral = 0.0
        self._prev_error = 0.0
        self._filtered_deriv = 0.0
        self._initialized = False

    def compute(self, error: float, dt: float) -> float:
        if dt <= 1e-6:
            return self.kp * error

        self._integral = clamp(
            self._integral + error * dt,
            -self.integral_limit,
            self.integral_limit,
        )

        if self._initialized:
            raw_deriv = (error - self._prev_error) / dt
            self._filtered_deriv = 0.35 * raw_deriv + 0.65 * self._filtered_deriv
        else:
            self._filtered_deriv = 0.0
            self._initialized = True

        self._prev_error = error
        output = (
            self.kp * error
            + self.ki * self._integral
            + self.kd * self._filtered_deriv
        )
        if self.output_limit is not None:
            output = clamp(output, -self.output_limit, self.output_limit)
        return output


class AStarPlanner:
    """Clearance-aware 8-connected A* planner producing one shared payload path."""

    NEIGHBORS: Tuple[Tuple[int, int, float], ...] = (
        (1, 0, 1.0),
        (-1, 0, 1.0),
        (0, 1, 1.0),
        (0, -1, 1.0),
        (1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)),
        (-1, 1, math.sqrt(2.0)),
        (-1, -1, math.sqrt(2.0)),
    )

    def __init__(self, preferred_clearance: float = 1.65, clearance_weight: float = 5.2) -> None:
        self.preferred_clearance = preferred_clearance
        self.clearance_weight = clearance_weight

    def plan(self, env_map: EnvironmentMap, start: Vec2, goal: Vec2) -> List[Vec2]:
        """Plan a collision-free smoothed shared reference path from start to goal."""
        start_rc = env_map.world_to_grid(start)
        goal_rc = env_map.world_to_grid(goal)

        if not env_map.is_cell_free(start_rc[0], start_rc[1], inflated=True):
            start_rc = self._find_nearest_free(env_map, start_rc)
        if not env_map.is_cell_free(goal_rc[0], goal_rc[1], inflated=True):
            goal_rc = self._find_nearest_free(env_map, goal_rc)

        # Precompute clearance map for soft centering inside corridors and around obstacles
        clearance_grid: List[List[float]] = [
            [
                env_map.distance_to_nearest_obstacle(env_map.grid_to_world(r, c))
                for c in range(env_map.cols)
            ]
            for r in range(env_map.rows)
        ]

        open_heap: List[Tuple[float, float, Tuple[int, int]]] = []
        heapq.heappush(open_heap, (0.0, 0.0, start_rc))
        came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
        g_score: Dict[Tuple[int, int], float] = {start_rc: 0.0}
        closed = set()

        found = False
        while open_heap:
            _, current_g, current = heapq.heappop(open_heap)
            if current in closed:
                continue
            closed.add(current)

            if current == goal_rc:
                found = True
                break

            cr, cc = current
            for dr, dc, step_cost in self.NEIGHBORS:
                nr, nc = cr + dr, cc + dc
                if not env_map.is_cell_free(nr, nc, inflated=True):
                    continue
                # Prevent diagonal corner-cutting across occupied cells
                if dr != 0 and dc != 0:
                    if not (
                        env_map.is_cell_free(cr + dr, cc, inflated=True)
                        and env_map.is_cell_free(cr, cc + dc, inflated=True)
                    ):
                        continue

                nxt = (nr, nc)
                if nxt in closed:
                    continue

                # Clearance penalty keeps path centered in narrow passages and away from walls
                clr = clearance_grid[nr][nc]
                penalty = 0.0
                if clr < self.preferred_clearance:
                    span = max(0.15, self.preferred_clearance - env_map.inflation_radius)
                    ratio = clamp((self.preferred_clearance - clr) / span, 0.0, 1.0)
                    penalty = self.clearance_weight * (ratio * ratio)

                tentative_g = current_g + step_cost * (1.0 + penalty)
                if tentative_g < g_score.get(nxt, float("inf")):
                    came_from[nxt] = current
                    g_score[nxt] = tentative_g
                    h = math.hypot(goal_rc[0] - nr, goal_rc[1] - nc)
                    heapq.heappush(open_heap, (tentative_g + h, tentative_g, nxt))

        if not found:
            return [start, goal]

        # Reconstruct grid path
        cells: List[Tuple[int, int]] = []
        node = goal_rc
        while node in came_from:
            cells.append(node)
            node = came_from[node]
        cells.append(start_rc)
        cells.reverse()

        world_pts = [env_map.grid_to_world(r, c) for r, c in cells]
        world_pts[0] = start
        world_pts[-1] = goal

        # Smooth while verifying obstacle clearance
        smoothed = smooth_path(world_pts, weight_data=0.32, weight_smooth=0.28, iterations=35, resample_step=0.20)
        safe_path: List[Vec2] = []
        for idx, pt in enumerate(smoothed):
            if env_map.distance_to_nearest_obstacle(pt) < env_map.inflation_radius * 0.92:
                # Fall back to closest unsmoothed point if smoothing drifted too close
                fallback_idx = min(len(world_pts) - 1, int(idx * len(world_pts) / max(1, len(smoothed))))
                safe_path.append(world_pts[fallback_idx])
            else:
                safe_path.append(pt)
        safe_path[0] = start
        safe_path[-1] = goal
        return safe_path

    @staticmethod
    def _find_nearest_free(env_map: EnvironmentMap, rc: Tuple[int, int]) -> Tuple[int, int]:
        r0, c0 = rc
        for radius in range(1, 10):
            for dr in range(-radius, radius + 1):
                for dc in range(-radius, radius + 1):
                    r, c = r0 + dr, c0 + dc
                    if env_map.is_cell_free(r, c, inflated=True):
                        return (r, c)
        return rc


class FormationFSM:
    """Finite State Machine coordinating adaptive formation transitions."""

    def __init__(self, config: FormationConfig) -> None:
        self.config = config
        self.state = FormationState.WIDE_FORMATION
        self.alpha = 0.0  # 0.0 = WIDE, 1.0 = NARROW
        self.transition_count = 0
        self.history: List[Tuple[float, str]] = [(0.0, self.state.value)]

    def reset(self) -> None:
        self.state = FormationState.WIDE_FORMATION
        self.alpha = 0.0
        self.transition_count = 0
        self.history = [(0.0, self.state.value)]

    def _set_state(self, new_state: FormationState, sim_time: float) -> None:
        if new_state != self.state:
            self.state = new_state
            self.history.append((sim_time, new_state.value))
            if new_state in (
                FormationState.TRANSITION_TO_NARROW,
                FormationState.TRANSITION_TO_WIDE,
            ):
                self.transition_count += 1

    def update(
        self,
        corridor_scan: CorridorScan,
        at_goal: bool,
        dt: float,
        sim_time: float,
    ) -> Tuple[FormationState, float, float]:
        """Update FSM state and smooth formation blend parameter alpha in [0, 1].

        Returns:
            (state, alpha, d_alpha_dt)
        """
        if at_goal:
            self._set_state(FormationState.GOAL_REACHED, sim_time)
            return (self.state, self.alpha, 0.0)

        rate = 1.0 / max(0.25, self.config.transition_duration)
        d_alpha = 0.0

        if self.state == FormationState.WIDE_FORMATION:
            self.alpha = 0.0
            if corridor_scan.narrow_ahead:
                self._set_state(FormationState.TRANSITION_TO_NARROW, sim_time)

        elif self.state == FormationState.TRANSITION_TO_NARROW:
            d_alpha = rate
            self.alpha = min(1.0, self.alpha + d_alpha * dt)
            if self.alpha >= 1.0:
                self.alpha = 1.0
                d_alpha = 0.0
                self._set_state(FormationState.NARROW_FORMATION, sim_time)

        elif self.state == FormationState.NARROW_FORMATION:
            self.alpha = 1.0
            # Only widen once BOTH ahead and trailing robot zone are wide enough
            if (not corridor_scan.narrow_ahead) and (not corridor_scan.narrow_behind):
                self._set_state(FormationState.TRANSITION_TO_WIDE, sim_time)

        elif self.state == FormationState.TRANSITION_TO_WIDE:
            if corridor_scan.narrow_ahead:
                self._set_state(FormationState.TRANSITION_TO_NARROW, sim_time)
            else:
                d_alpha = -rate
                self.alpha = max(0.0, self.alpha + d_alpha * dt)
                if self.alpha <= 0.0:
                    self.alpha = 0.0
                    d_alpha = 0.0
                    self._set_state(FormationState.WIDE_FORMATION, sim_time)

        return (self.state, self.alpha, d_alpha)


@dataclass
class ControlOutput:
    leader_pos: Vec2
    leader_heading: float
    leader_speed: float
    path_progress: float
    fsm_state: FormationState
    formation_alpha: float
    local_offsets: List[Vec2]
    target_positions: List[Vec2]
    commands: List[Tuple[float, float]]  # (v_cmd, omega_cmd) per AMR
    corridor_scan: CorridorScan


class VirtualLeaderFollower:
    """Coordinates Virtual Leader path advancement, adaptive offsets, and PID tracking."""

    def __init__(self, sim_config: SimulationConfig) -> None:
        self.sim_config = sim_config
        self.f_cfg = sim_config.formation
        self.p_cfg = sim_config.pid

        self.planner = AStarPlanner()
        self.fsm = FormationFSM(self.f_cfg)

        self.path: List[Vec2] = []
        self.arclengths: List[float] = []
        self.leader_s = 0.0
        self.leader_pos: Vec2 = (0.0, 0.0)
        self.leader_heading = 0.0
        self.leader_speed = 0.0
        self.leader_omega = 0.0

        # Per-AMR decoupled PID controllers (longitudinal + heading)
        self.v_pids = [
            PIDController(self.p_cfg.kp_pos, self.p_cfg.ki_pos, self.p_cfg.kd_pos, self.p_cfg.integral_limit)
            for _ in range(3)
        ]
        self.w_pids = [
            PIDController(self.p_cfg.kp_heading, self.p_cfg.ki_heading, self.p_cfg.kd_heading, self.p_cfg.integral_limit)
            for _ in range(3)
        ]

    def initialize_mission(self, env_map: EnvironmentMap) -> List[Vec2]:
        """Compute shared A* reference path and reset leader/FSM/PID state."""
        start_xy = (env_map.start[0], env_map.start[1])
        self.path = self.planner.plan(env_map, start_xy, env_map.goal)
        self.arclengths = polyline_arclengths(self.path)

        self.leader_s = 0.0
        pos, heading = sample_polyline(self.path, self.arclengths, 0.0)
        self.leader_pos = pos
        self.leader_heading = heading
        self.leader_speed = 0.0
        self.leader_omega = 0.0

        self.fsm.reset()
        for pid in self.v_pids + self.w_pids:
            pid.reset()
        return self.path

    def compute_local_offset(self, robot_idx: int, alpha: float) -> Vec2:
        """Compute collision-free formation offset in Virtual Leader frame for alpha in [0, 1].

        Uses asymmetric longitudinal-first / lateral-second easing so rear robots
        (AMR-2 and AMR-3) slide aft behind the payload before closing laterally,
        preventing any payload corner clip or inter-robot overlap during transitions.
        """
        u = smoothstep(alpha)
        wx, wy = self.f_cfg.wide_offsets[robot_idx]
        nx, ny = self.f_cfg.narrow_offsets[robot_idx]

        if robot_idx == 0:
            # Front AMR-1 shifts subtly along the centerline
            return (wx + (nx - wx) * u, wy + (ny - wy) * u)

        if robot_idx == 1:
            # AMR-2 slides aft early, then glides cleanly behind payload
            ux = 1.0 - math.pow(1.0 - u, 2.4)
            uy = math.pow(u, 2.0)
            return (wx + (nx - wx) * ux, wy + (ny - wy) * uy)

        # AMR-3 slides further aft first, then closes inline behind AMR-2
        ux = 1.0 - math.pow(1.0 - u, 2.7)
        uy = math.pow(u, 2.2)
        return (wx + (nx - wx) * ux, wy + (ny - wy) * uy)

    def compute_local_offset_velocity(self, robot_idx: int, alpha: float, d_alpha_dt: float) -> Vec2:
        """Numerical derivative d(offset_i)/dt in Virtual Leader frame for feedforward tracking."""
        if abs(d_alpha_dt) < 1e-6:
            return (0.0, 0.0)
        eps = 1e-3
        a0 = clamp(alpha - eps, 0.0, 1.0)
        a1 = clamp(alpha + eps, 0.0, 1.0)
        da = max(1e-6, a1 - a0)
        p0 = self.compute_local_offset(robot_idx, a0)
        p1 = self.compute_local_offset(robot_idx, a1)
        return (((p1[0] - p0[0]) / da) * d_alpha_dt, ((p1[1] - p0[1]) / da) * d_alpha_dt)

    def compute_world_slot(
        self,
        robot_idx: int,
        leader_s: float,
        alpha: float,
    ) -> Tuple[Vec2, float]:
        """Compute world-space formation slot (pos, heading) in path-curvilinear coordinates.

        Longitudinal offset ox advances along the shared A* path arc-length
        (s_i = leader_s + ox) and lateral offset oy shifts perpendicular to the
        path tangent at s_i. This eliminates rigid pole nose/tail swing when
        entering or exiting narrow passages while remaining identical to rigid
        local offsets on straight segments.
        """
        ox, oy = self.compute_local_offset(robot_idx, alpha)
        total_len = self.arclengths[-1] if self.arclengths else 0.0
        target_s = leader_s + ox

        if target_s < 0.0:
            base_pos, heading = sample_polyline(self.path, self.arclengths, 0.0)
            pos = local_to_world((target_s, oy), base_pos, heading)
            return (pos, heading)
        if target_s > total_len:
            base_pos, heading = sample_polyline(self.path, self.arclengths, total_len)
            pos = local_to_world((target_s - total_len, oy), base_pos, heading)
            return (pos, heading)

        base_pos, heading = sample_polyline(self.path, self.arclengths, target_s)
        pos = local_to_world((0.0, oy), base_pos, heading)
        return (pos, heading)

    def compute_slot_velocity(
        self,
        robot_idx: int,
        leader_s: float,
        leader_speed: float,
        alpha: float,
        d_alpha_dt: float,
    ) -> Vec2:
        """Finite-difference world velocity of curvilinear formation slot i."""
        eps = 0.02
        p_now, _ = self.compute_world_slot(robot_idx, leader_s, alpha)
        s_next = leader_s + leader_speed * eps
        a_next = clamp(alpha + d_alpha_dt * eps, 0.0, 1.0)
        p_next, _ = self.compute_world_slot(robot_idx, s_next, a_next)
        return ((p_next[0] - p_now[0]) / eps, (p_next[1] - p_now[1]) / eps)

    def step(
        self,
        env_map: EnvironmentMap,
        robot_poses: Sequence[Tuple[float, float, float]],
        dt: float,
        sim_time: float,
    ) -> ControlOutput:
        """Advance Virtual Leader, update FSM, and calculate PID velocity commands."""
        total_len = self.arclengths[-1] if self.arclengths else 0.0

        # 1. Environmental narrow-passage scanning along shared path
        corridor_scan = Sensors.scan_corridor_along_path(
            env_map=env_map,
            path=self.path,
            arclengths=self.arclengths,
            leader_s=self.leader_s,
            lookahead_dist=self.f_cfg.lookahead_distance,
            rear_clear_dist=self.f_cfg.rear_clear_distance,
            narrow_enter_width=self.f_cfg.narrow_enter_width,
            narrow_exit_width=self.f_cfg.narrow_exit_width,
        )

        # 2. Check current tracking error for leader-follower pace coupling
        current_targets = [
            self.compute_world_slot(i, self.leader_s, self.fsm.alpha)[0]
            for i in range(3)
        ]
        max_tracking_err = max(
            distance((robot_poses[i][0], robot_poses[i][1]), current_targets[i])
            for i in range(3)
        )

        at_end_of_path = (total_len - self.leader_s) <= 0.06
        at_goal = at_end_of_path and (max_tracking_err <= self.sim_config.goal_tolerance)

        # 3. Update FSM & smooth formation blend parameter alpha
        fsm_state, alpha, d_alpha_dt = self.fsm.update(corridor_scan, at_goal, dt, sim_time)

        # 4. Determine Virtual Leader speed with curvature + formation + tracking-error modulation
        if fsm_state == FormationState.GOAL_REACHED or at_end_of_path:
            desired_leader_v = 0.0
        else:
            if fsm_state == FormationState.WIDE_FORMATION:
                base_v = self.f_cfg.leader_speed_wide
            elif fsm_state == FormationState.NARROW_FORMATION:
                base_v = self.f_cfg.leader_speed_narrow
            else:
                base_v = self.f_cfg.leader_speed_transition

            # Look ahead along path to slow smoothly for curves
            _, ahead_heading = sample_polyline(
                self.path, self.arclengths, min(total_len, self.leader_s + 0.90)
            )
            turn_angle = abs(normalize_angle(ahead_heading - self.leader_heading))
            turn_scale = 1.0 / (1.0 + 1.35 * turn_angle)

            # Feedback coupling: slow virtual leader if any follower lags
            lag_scale = 1.0 / (1.0 + 2.4 * max(0.0, max_tracking_err - 0.14))

            # Gentle arrival deceleration over last 1.2 meters
            rem = max(0.0, total_len - self.leader_s)
            arrival_scale = clamp(rem / 1.2, 0.22, 1.0) if rem < 1.2 else 1.0

            desired_leader_v = base_v * turn_scale * lag_scale * arrival_scale

        # Advance virtual leader along shared path
        prev_heading = self.leader_heading
        self.leader_speed = desired_leader_v
        self.leader_s = min(total_len, self.leader_s + desired_leader_v * dt)
        new_pos, target_heading = sample_polyline(self.path, self.arclengths, self.leader_s)
        self.leader_pos = new_pos

        # Smooth heading slew so payload rotates smoothly along the path
        h_diff = normalize_angle(target_heading - self.leader_heading)
        max_dh = 1.85 * dt
        self.leader_heading = normalize_angle(self.leader_heading + clamp(h_diff, -max_dh, max_dh))
        self.leader_omega = normalize_angle(self.leader_heading - prev_heading) / max(dt, 1e-6)

        # 5. Compute updated curvilinear formation slots & feedforward velocities
        local_offsets = [self.compute_local_offset(i, alpha) for i in range(3)]
        slot_poses = [self.compute_world_slot(i, self.leader_s, alpha) for i in range(3)]
        target_positions = [sp[0] for sp in slot_poses]

        commands: List[Tuple[float, float]] = []
        for i in range(3):
            rx, ry, rtheta = robot_poses[i]
            (tx, ty), slot_heading = slot_poses[i]
            slot_vx, slot_vy = self.compute_slot_velocity(
                i, self.leader_s, self.leader_speed, alpha, d_alpha_dt
            )

            dx = tx - rx
            dy = ty - ry
            dist_err = math.hypot(dx, dy)

            if fsm_state == FormationState.GOAL_REACHED:
                e_theta = normalize_angle(slot_heading - rtheta)
                v_cmd = 0.0
                w_cmd = self.w_pids[i].compute(e_theta, dt) if abs(e_theta) > 0.03 else 0.0
                commands.append((v_cmd, w_cmd))
                continue

            # Desired world-space velocity vector = slot feedforward + proportional correction
            des_vx = slot_vx + 2.40 * dx
            des_vy = slot_vy + 2.40 * dy
            des_speed = math.hypot(des_vx, des_vy)

            if des_speed > 0.08:
                desired_heading = math.atan2(des_vy, des_vx)
            else:
                desired_heading = slot_heading

            heading_err = normalize_angle(desired_heading - rtheta)

            # Project position error onto robot's forward axis for longitudinal PID
            e_long = dx * math.cos(rtheta) + dy * math.sin(rtheta)
            v_ff_proj = slot_vx * math.cos(rtheta) + slot_vy * math.sin(rtheta)

            align_factor = max(0.20, math.cos(heading_err))
            if abs(heading_err) > 2.55 and dist_err > 0.20:
                rev_err = normalize_angle(heading_err + math.pi)
                v_cmd = v_ff_proj + self.v_pids[i].compute(e_long, dt)
                w_cmd = self.leader_omega + self.w_pids[i].compute(rev_err, dt)
            else:
                v_cmd = (v_ff_proj + self.v_pids[i].compute(e_long, dt)) * align_factor
                w_cmd = self.leader_omega + self.w_pids[i].compute(heading_err, dt)

            commands.append((v_cmd, w_cmd))

        progress = (self.leader_s / total_len) if total_len > 1e-6 else 1.0
        return ControlOutput(
            leader_pos=self.leader_pos,
            leader_heading=self.leader_heading,
            leader_speed=self.leader_speed,
            path_progress=clamp(progress, 0.0, 1.0),
            fsm_state=fsm_state,
            formation_alpha=alpha,
            local_offsets=local_offsets,
            target_positions=target_positions,
            commands=commands,
            corridor_scan=corridor_scan,
        )


class Processors:
    """High-level processor facade integrating A*, FSM, Virtual Leader-Follower, and PID."""

    def __init__(self, sim_config: SimulationConfig | None = None) -> None:
        self.config = sim_config or SimulationConfig()
        self.controller = VirtualLeaderFollower(self.config)
        self.path: List[Vec2] = []

    def plan_mission(self, env_map: EnvironmentMap) -> List[Vec2]:
        self.path = self.controller.initialize_mission(env_map)
        return self.path

    def compute_step(
        self,
        env_map: EnvironmentMap,
        robot_poses: Sequence[Tuple[float, float, float]],
        dt: float,
        sim_time: float,
    ) -> ControlOutput:
        return self.controller.step(env_map, robot_poses, dt, sim_time)
