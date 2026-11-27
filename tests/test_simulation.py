"""Automated verification suite for Project 05 (headless end-to-end & unit tests)."""

from __future__ import annotations

import math
import os
import sys
import unittest

# Ensure 05/ root is on sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from component.actuator import Actuators
from component.processor import AStarPlanner, FormationState, PIDController
from core.application import Application
from core.config import SimulationConfig
from core.map import EnvironmentMap
from utils.utils import distance, normalize_angle, obb_intersects_aabb, obb_intersects_obb


class TestProject05Simulation(unittest.TestCase):
    def test_math_and_collision_helpers(self) -> None:
        self.assertAlmostEqual(normalize_angle(3.0 * math.pi), math.pi, places=5)
        self.assertAlmostEqual(normalize_angle(-3.0 * math.pi), math.pi, places=5)
        self.assertTrue(obb_intersects_aabb((1.0, 1.0), 1.0, 0.5, 0.0, (1.2, 0.8, 1.0, 1.0)))
        self.assertFalse(obb_intersects_aabb((1.0, 1.0), 1.0, 0.5, 0.0, (5.0, 5.0, 1.0, 1.0)))
        self.assertTrue(obb_intersects_obb((0.0, 0.0), 0.6, 0.4, 0.0, (0.4, 0.0), 0.6, 0.4, 0.0))
        self.assertFalse(obb_intersects_obb((0.0, 0.0), 0.6, 0.4, 0.0, (2.0, 0.0), 0.6, 0.4, 0.0))

    def test_actuator_velocity_and_acceleration_limits(self) -> None:
        act = Actuators()
        v1, w1 = act.apply(10.0, 20.0, dt=0.1)
        self.assertLessEqual(v1, act.config.max_linear_accel * 0.1 + 1e-6)
        self.assertLessEqual(w1, act.config.max_angular_accel * 0.1 + 1e-6)
        for _ in range(50):
            v1, w1 = act.apply(10.0, 20.0, dt=0.1)
        self.assertLessEqual(v1, act.config.max_linear_vel + 1e-6)
        self.assertLessEqual(w1, act.config.max_angular_vel + 1e-6)

    def test_pid_controller_stability(self) -> None:
        pid = PIDController(kp=2.0, ki=0.2, kd=0.1, integral_limit=1.0)
        val = 0.0
        target = 1.0
        for _ in range(120):
            u = pid.compute(target - val, 0.05)
            val += u * 0.05
        self.assertAlmostEqual(val, target, delta=0.05)

    def test_astar_plans_valid_shared_path_through_narrow_passage(self) -> None:
        env = EnvironmentMap()
        planner = AStarPlanner()
        path = planner.plan(env, (env.start[0], env.start[1]), env.goal)
        self.assertGreater(len(path), 20)
        self.assertAlmostEqual(distance(path[0], (env.start[0], env.start[1])), 0.0, places=3)
        self.assertAlmostEqual(distance(path[-1], env.goal), 0.0, places=3)
        # Verify every point stays clear of all walls/obstacles
        for pt in path:
            self.assertGreater(env.distance_to_nearest_obstacle(pt), 0.40)

    def test_full_mission_industrial_bulkhead(self) -> None:
        app = Application(scenario_key="industrial_bulkhead", headless=True)
        init_len, init_wid = app.payload.length, app.payload.width

        seen_states = set()
        for _ in range(3600):  # up to 60s sim time
            ctrl = app.step_simulation()
            seen_states.add(ctrl.fsm_state)
            # Payload dimensions must remain strictly constant
            self.assertEqual(app.payload.length, init_len)
            self.assertEqual(app.payload.width, init_wid)
            if ctrl.fsm_state == FormationState.GOAL_REACHED:
                break

        self.assertTrue(app.metrics.goal_reached, "Mission did not reach destination.")
        self.assertIn(FormationState.WIDE_FORMATION, seen_states)
        self.assertIn(FormationState.TRANSITION_TO_NARROW, seen_states)
        self.assertIn(FormationState.NARROW_FORMATION, seen_states)
        self.assertIn(FormationState.TRANSITION_TO_WIDE, seen_states)
        self.assertEqual(app.metrics.collisions, 0, "Zero obstacle/robot collisions required.")
        self.assertEqual(app.metrics.payload_collisions, 0, "Payload must not hit obstacles.")
        self.assertEqual(app.metrics.robot_overlaps, 0, "Robots must not overlap.")
        self.assertGreaterEqual(app.metrics.min_robot_spacing, 0.72)

    def test_full_mission_dual_bottleneck(self) -> None:
        app = Application(scenario_key="dual_bottleneck", headless=True)
        metrics = app.run_headless(max_sim_time=75.0)
        self.assertTrue(metrics.goal_reached, "Dual bottleneck mission did not reach destination.")
        self.assertEqual(metrics.collisions, 0)
        self.assertEqual(metrics.payload_collisions, 0)
        self.assertEqual(metrics.robot_overlaps, 0)
        self.assertGreaterEqual(metrics.transitions, 3)

    def test_pause_resume_and_reset(self) -> None:
        app = Application(scenario_key="industrial_bulkhead", headless=True)
        app.toggle_pause()
        self.assertTrue(app.paused)
        app.toggle_pause()
        self.assertFalse(app.paused)

        for _ in range(120):
            app.step_simulation()
        self.assertGreater(app.metrics.sim_time, 1.5)

        app.reset()
        self.assertAlmostEqual(app.metrics.sim_time, 0.0, places=5)
        self.assertEqual(app.processor.controller.fsm.state, FormationState.WIDE_FORMATION)
        self.assertEqual(len(app.robots), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
