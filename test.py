"""Main entry point for Project 05: Multi-AMR Adaptive Formation Control."""

from __future__ import annotations

import argparse
import sys

from core.application import Application


class Test(Application):
    """Application runner preserving starter entry-point structure."""

    def initialize(self) -> None:
        print(
            f"[Project 05] Initialized scenario '{self.env_map.scenario.name}' "
            f"with {len(self.robots)} AMRs and {self.payload.length:.2f}m x {self.payload.width:.2f}m payload."
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Three-AMR Cooperative Rectangular Payload Formation Simulator (Project 05)"
    )
    parser.add_argument(
        "--scenario",
        choices=["industrial_bulkhead", "dual_bottleneck"],
        default="industrial_bulkhead",
        help="Predefined simulation map scenario.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run a complete headless simulation without opening a Pygame window.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    app = Test(scenario_key=args.scenario, headless=args.headless)
    try:
        if args.headless:
            metrics = app.run_headless(max_sim_time=60.0)
            print(
                f"[Project 05] Completed={metrics.goal_reached} | "
                f"Time={metrics.sim_time:.2f}s | "
                f"Transitions={metrics.transitions} | "
                f"Collisions={metrics.collisions} | "
                f"RMS Error={metrics.rms_formation_error:.3f}m | "
                f"Min Spacing={metrics.min_robot_spacing:.2f}m"
            )
            return 0 if (metrics.goal_reached and metrics.collisions == 0) else 1
        app.run()
        return 0
    except KeyboardInterrupt:
        print("\n[Project 05] Simulation interrupted by user.")
        return 0
    except ModuleNotFoundError as exc:
        print(
            f"[Project 05] Missing dependency: {exc}. "
            "Install requirements with: pip install -r requirements.txt"
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
