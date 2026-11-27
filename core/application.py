"""Main simulation application orchestrating map, AMRs, payload, planning, and control."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from component.processor import ControlOutput, FormationState, Processors
from core.amr import AMR
from core.config import SimulationConfig, build_default_scenarios
from core.input import Input, VisualizationOptions
from core.map import EnvironmentMap
from core.payload import Payload
from utils.utils import distance, local_to_world, obb_intersects_obb


@dataclass
class PerformanceMetrics:
    sim_time: float = 0.0
    path_progress: float = 0.0
    formation_error: float = 0.0
    max_formation_error: float = 0.0
    rms_formation_error: float = 0.0
    min_obstacle_clearance: float = float("inf")
    min_robot_spacing: float = float("inf")
    corridor_width_ahead: float = 8.0
    collisions: int = 0
    robot_overlaps: int = 0
    payload_collisions: int = 0
    transitions: int = 0
    goal_reached: bool = False
    _sq_err_sum: float = 0.0
    _sample_count: int = 0
    _in_collision_prev: bool = False

    def to_dict(self) -> Dict[str, object]:
        return {
            "sim_time": self.sim_time,
            "path_progress": self.path_progress,
            "formation_error": self.formation_error,
            "max_formation_error": self.max_formation_error,
            "rms_formation_error": self.rms_formation_error,
            "min_obstacle_clearance": 0.0 if math.isinf(self.min_obstacle_clearance) else self.min_obstacle_clearance,
            "min_robot_spacing": 0.0 if math.isinf(self.min_robot_spacing) else self.min_robot_spacing,
            "corridor_width_ahead": self.corridor_width_ahead,
            "collisions": self.collisions,
            "robot_overlaps": self.robot_overlaps,
            "payload_collisions": self.payload_collisions,
            "transitions": self.transitions,
            "goal_reached": self.goal_reached,
        }


class Application:
    """Integrated multi-AMR cooperative payload simulation application."""

    AMR_COLORS: Tuple[Tuple[int, int, int], ...] = (
        (2, 132, 199),   # AMR-1 Front Lead (Azure)
        (13, 148, 136),  # AMR-2 Rear-Left (Teal)
        (79, 70, 229),   # AMR-3 Rear-Right (Indigo)
    )
    AMR_ROLES: Tuple[str, ...] = ("Front Leader", "Rear-Left", "Rear-Right")

    def __init__(
        self,
        config: Optional[SimulationConfig] = None,
        scenario_key: Optional[str] = None,
        headless: bool = False,
        screenSize: Optional[List[int]] = None,
    ) -> None:
        self.config = config or SimulationConfig()
        if screenSize is not None and len(screenSize) == 2:
            self.config.screen_width = int(screenSize[0])
            self.config.screen_height = int(screenSize[1])

        self.headless = headless
        self.scenarios = build_default_scenarios()
        self.scenario_keys = list(self.scenarios.keys())
        self.scenario_key = scenario_key or self.config.default_scenario
        if self.scenario_key not in self.scenarios:
            self.scenario_key = self.scenario_keys[0]

        self.running = True
        self.paused = False
        self.speed_multiplier = 1.0
        self.vis_options = VisualizationOptions()

        self.env_map: EnvironmentMap
        self.processor = Processors(self.config)
        self.robots: List[AMR] = []
        self.payload: Payload
        self.planned_path: List[Tuple[float, float]] = []
        self.last_control: Optional[ControlOutput] = None
        self.metrics = PerformanceMetrics()

        self.graphic = None
        self.input: Optional[Input] = None
        self.clock = None

        if not self.headless:
            from core.graphic import Graphics
            import pygame

            self.graphic = Graphics((self.config.screen_width, self.config.screen_height))
            self.input = Input()
            self.clock = pygame.time.Clock()

        self._setup_scenario(self.scenario_key)

    def _setup_scenario(self, scenario_key: str) -> None:
        """Initialize map, A* path, Virtual Leader, 3 AMRs, and rigid Payload."""
        self.scenario_key = scenario_key
        scenario = self.scenarios[scenario_key]
        self.env_map = EnvironmentMap(
            scenario=scenario,
            inflation_radius=self.config.planning_inflation,
        )
        self.planned_path = self.processor.plan_mission(self.env_map)

        leader_pos = self.processor.controller.leader_pos
        leader_heading = self.processor.controller.leader_heading

        # Spawn rigid rectangular payload at start pose
        self.payload = Payload(
            x=leader_pos[0],
            y=leader_pos[1],
            heading=leader_heading,
            config=self.config.payload,
        )

        # Spawn 3 AMRs at exact Wide Formation curvilinear slots around the payload
        self.robots = []
        for idx in range(3):
            (rx, ry), rheading = self.processor.controller.compute_world_slot(idx, 0.0, 0.0)
            amr = AMR(
                robot_id=f"AMR-{idx + 1}",
                role=self.AMR_ROLES[idx],
                x=rx,
                y=ry,
                heading=rheading,
                color=self.AMR_COLORS[idx],
                config=self.config.robot,
                sensor_range=self.config.sensor_range,
                sensor_rays=self.config.sensor_rays,
            )
            amr.target_pos = (rx, ry)
            amr.sense(self.env_map)
            self.robots.append(amr)

        self.metrics = PerformanceMetrics()
        self.last_control = None
        self.paused = False

    def reset(self) -> None:
        """Reset simulation cleanly to the initial Wide Formation at Start Bay."""
        self._setup_scenario(self.scenario_key)

    def cycle_scenario(self) -> None:
        """Switch to the next predefined map scenario."""
        idx = self.scenario_keys.index(self.scenario_key)
        next_key = self.scenario_keys[(idx + 1) % len(self.scenario_keys)]
        self._setup_scenario(next_key)

    def set_speed(self, multiplier: float) -> None:
        self.speed_multiplier = max(0.25, min(8.0, float(multiplier)))

    def toggle_pause(self) -> None:
        self.paused = not self.paused

    def initialize(self) -> None:
        """Hook for subclasses (preserves starter-code extension pattern)."""

    def update(self) -> None:
        """Hook for subclasses (preserves starter-code extension pattern)."""

    def step_simulation(self, dt: Optional[float] = None) -> ControlOutput:
        """Execute one integrated simulation step: Sense -> Plan/Control -> Actuate -> Collide."""
        step_dt = self.config.dt if dt is None else float(dt)

        # 1. Environmental sensing for all 3 AMRs
        for robot in self.robots:
            robot.sense(self.env_map)

        # 2. Integrated FSM + Virtual Leader-Follower + PID control
        poses = [robot.pose for robot in self.robots]
        control = self.processor.compute_step(
            env_map=self.env_map,
            robot_poses=poses,
            dt=step_dt,
            sim_time=self.metrics.sim_time,
        )
        self.last_control = control

        # 3. Actuate and integrate robot kinematics
        for idx, robot in enumerate(self.robots):
            v_cmd, w_cmd = control.commands[idx]
            robot.target_pos = control.target_positions[idx]
            robot.update(v_cmd, w_cmd, step_dt)
            robot.tracking_error = distance(robot.position, robot.target_pos)

        # 4. Update rigid rectangular payload coupled to the 3 AMRs
        self.payload.update_from_formation(
            robot_positions=[r.position for r in self.robots],
            local_offsets=control.local_offsets,
            leader_heading=control.leader_heading,
            dt=step_dt,
            leader_pos=control.leader_pos,
            target_positions=control.target_positions,
        )

        # 5. Collision checking & performance metrics update
        self._evaluate_safety_and_metrics(control, step_dt)
        return control

    def _evaluate_safety_and_metrics(self, control: ControlOutput, dt: float) -> None:
        m = self.metrics
        if control.fsm_state != FormationState.GOAL_REACHED:
            m.sim_time += dt
        else:
            m.goal_reached = True

        m.path_progress = control.path_progress
        m.corridor_width_ahead = control.corridor_scan.min_forward_width
        m.transitions = self.processor.controller.fsm.transition_count

        # Formation tracking error
        errs = [r.tracking_error for r in self.robots]
        mean_err = sum(errs) / len(errs)
        m.formation_error = mean_err
        m.max_formation_error = max(m.max_formation_error, max(errs))
        m._sq_err_sum += sum(e * e for e in errs) / len(errs)
        m._sample_count += 1
        m.rms_formation_error = math.sqrt(m._sq_err_sum / m._sample_count)

        # Obstacle clearance & collision checking (robots + payload)
        any_collision = False
        for robot in self.robots:
            clr = max(0.0, robot.last_sensor.min_obstacle_distance - robot.width * 0.5)
            m.min_obstacle_clearance = min(m.min_obstacle_clearance, clr)
            if self.env_map.check_obb_collision(
                robot.position, robot.length, robot.width, robot.heading
            ):
                any_collision = True

        payload_clr = max(
            0.0,
            self.env_map.distance_to_nearest_obstacle(self.payload.position) - self.payload.width * 0.5,
        )
        m.min_obstacle_clearance = min(m.min_obstacle_clearance, payload_clr)

        if self.env_map.check_obb_collision(
            self.payload.position, self.payload.length, self.payload.width, self.payload.heading
        ):
            any_collision = True
            if not m._in_collision_prev:
                m.payload_collisions += 1

        # Inter-robot spacing & overlap detection
        for i in range(len(self.robots)):
            for j in range(i + 1, len(self.robots)):
                ri, rj = self.robots[i], self.robots[j]
                sep = distance(ri.position, rj.position)
                m.min_robot_spacing = min(m.min_robot_spacing, sep)
                if obb_intersects_obb(
                    ri.position, ri.length, ri.width, ri.heading,
                    rj.position, rj.length, rj.width, rj.heading,
                ):
                    any_collision = True
                    if not m._in_collision_prev:
                        m.robot_overlaps += 1

        if any_collision and not m._in_collision_prev:
            m.collisions += 1
        m._in_collision_prev = any_collision

    def run_headless(self, max_sim_time: float = 60.0) -> PerformanceMetrics:
        """Run the full mission headlessly until GOAL_REACHED or timeout."""
        self.initialize()
        steps = int(math.ceil(max_sim_time / self.config.dt))
        for _ in range(steps):
            self.update()
            control = self.step_simulation(self.config.dt)
            if control.fsm_state == FormationState.GOAL_REACHED:
                break
        return self.metrics

    def run(self) -> None:
        """Start the interactive real-time Pygame simulation loop."""
        if self.headless:
            self.run_headless()
            return

        import pygame

        self.initialize()
        accumulator = 0.0

        try:
            while self.running:
                frame_dt = min(0.05, self.clock.tick(60) / 1000.0)
                cmd = self.input.poll()

                if cmd.quit_requested or self.input.quit:
                    self.running = False
                    break
                if cmd.toggle_pause:
                    self.toggle_pause()
                if cmd.reset_requested:
                    self.reset()
                    accumulator = 0.0
                if cmd.cycle_scenario:
                    self.cycle_scenario()
                    accumulator = 0.0
                if cmd.speed_multiplier is not None:
                    self.set_speed(cmd.speed_multiplier)
                if cmd.speed_delta != 0:
                    presets = Input.SPEED_PRESETS
                    cur_idx = min(range(len(presets)), key=lambda i: abs(presets[i] - self.speed_multiplier))
                    nxt_idx = max(0, min(len(presets) - 1, cur_idx + cmd.speed_delta))
                    self.set_speed(presets[nxt_idx])
                for toggle_key in cmd.toggles:
                    if hasattr(self.vis_options, toggle_key):
                        setattr(self.vis_options, toggle_key, not getattr(self.vis_options, toggle_key))

                self.update()

                if cmd.step_once and self.paused:
                    self.step_simulation(self.config.dt)
                elif not self.paused:
                    accumulator += frame_dt * self.speed_multiplier
                    max_substeps = 12
                    substeps = 0
                    while accumulator >= self.config.dt and substeps < max_substeps:
                        self.step_simulation(self.config.dt)
                        accumulator -= self.config.dt
                        substeps += 1

                buttons = self.graphic.render(
                    env_map=self.env_map,
                    robots=self.robots,
                    payload=self.payload,
                    path=self.planned_path,
                    control=self.last_control,
                    metrics=self.metrics.to_dict(),
                    options=self.vis_options,
                    paused=self.paused,
                    speed=self.speed_multiplier,
                )
                self.input.register_buttons(buttons)
        finally:
            pygame.quit()
