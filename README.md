# Project 05 — Multi-AMR Adaptive Formation Control Simulator

A complete 2D Python/Pygame simulation of **three Autonomous Mobile Robots (AMRs)** cooperatively transporting a rigid **rectangular payload** through static obstacles and narrow industrial passages using four integrated control and planning algorithms:

1. **A\* Path Planning** (`component/processor.py` -> `AStarPlanner`)
2. **Finite State Machine (FSM)** (`component/processor.py` -> `FormationFSM`)
3. **Virtual Leader–Follower Formation Control** (`component/processor.py` -> `VirtualLeaderFollower`)
4. **PID Motion Control** (`component/processor.py` -> `PIDController`)

---

## Directory Structure

```text
05/
├── .vscode/
│   └── settings.json
├── component/
│   ├── __init__.py
│   ├── actuator.py      # Velocity & acceleration limits for differential-drive AMRs
│   ├── processor.py     # A*, FSM, Virtual Leader-Follower, and PID controllers
│   └── sensor.py        # Obstacle proximity rays & forward/rear corridor width scanner
├── core/
│   ├── __init__.py
│   ├── amr.py           # AMR robot model connecting actuator and sensor interfaces
│   ├── application.py   # Main simulation loop, collision checks, metrics, headless mode
│   ├── config.py        # Centralized geometry, formation offsets, PID gains, and maps
│   ├── graphic.py       # Real-time 2D Pygame renderer and live telemetry HUD
│   ├── input.py         # Keyboard and mouse simulation controls & visualization toggles
│   ├── map.py           # 2D environment, occupancy grids, raycasting, SAT collisions
│   └── payload.py       # Rigid rectangular payload with constant physical dimensions
├── utils/
│   ├── __init__.py
│   └── utils.py         # Math, 2D transforms, SAT collision geometry, path smoothing
├── tests/
│   └── test_simulation.py  # Automated headless unit & full-mission verification suite
├── test.py              # Main entry point (interactive GUI or --headless verification)
├── requirements.txt
└── README.md
```

---

## Installation & Execution

```bash
cd 05
pip install -r requirements.txt
python test.py
```

### Optional CLI Flags

```bash
# Run the second predefined map (two consecutive narrow passages)
python test.py --scenario dual_bottleneck

# Run a headless full-mission verification from the terminal
python test.py --headless

# Run the automated unit & end-to-end test suite
python -m unittest discover -s tests -v
```

---

## Implemented Algorithms

### 1. Clearance-Aware A\* Path Planning
- Plans **one shared reference path** for the payload from Start Bay to Destination Bay on an `0.25 m` occupancy grid (`core/map.py`).
- Applies hard inflation (`0.58 m`) for geometric safety plus a smooth quadratic clearance cost penalty (`preferred_clearance = 1.65 m`), automatically centering the path down narrow passages while keeping wide clearance around static obstacles in open halls.
- Smooths the resulting polyline via gradient-descent path smoothing with safety verification.

### 2. Finite State Machine (FSM)
Manages five formation states:
- `WIDE_FORMATION`: High lateral stability (`2.36 m` lateral span; `AMR-1` at front, `AMR-2` & `AMR-3` flanking rear corners).
- `TRANSITION_TO_NARROW`: Triggered proactively when the forward corridor scanner detects a passage narrower than `2.75 m` within `3.10 m` lookahead.
- `NARROW_FORMATION`: Inline tandem column (`0.72 m` lateral span matching payload width; `AMR-1` front, `AMR-2` and `AMR-3` trailing inline) passing through `1.90 m` passages with `>0.55 m` clearance per side.
- `TRANSITION_TO_WIDE`: Triggered only after **both** forward and trailing-robot (`2.75 m` rear) corridor scans confirm wide clearance (`>3.05 m`), preventing premature expansion into corridor walls.
- `GOAL_REACHED`: Latched once the virtual leader reaches the destination and all three AMRs settle within goal tolerance.

### 3. Virtual Leader–Follower Formation Control
- Tracks the single shared A\* path with a Virtual Leader pose `(x_L, y_L, theta_L)` that modulates speed for path curvature, formation transitions, and follower tracking error (leader-follower pace coupling).
- Computes smooth, asymmetric transition trajectories (`compute_local_offset`) where `AMR-2` and `AMR-3` slide longitudinally aft before closing laterally, preventing payload corner clips and inter-robot overlap throughout every transition.
- Feeds exact slot velocities (`v_slot = v_L + R(theta_L) * d(offset)/dt + omega_L x (R(theta_L) * offset)`) as feedforward terms to each AMR.

### 4. PID Motion Control & Actuators
- Each AMR runs decoupled longitudinal and heading `PIDController` loops with integral anti-windup and filtered derivative action.
- Commands pass through `Actuators` (`component/actuator.py`), which enforce physical linear/angular velocity and acceleration saturation before integrating midpoint unicycle kinematics.

---

## Simulation Controls

| Input | Action |
| :--- | :--- |
| `Space` / **Pause** button | Pause or resume simulation |
| `R` / **Reset** button | Reset fleet to Start Bay |
| `S` | Advance a single fixed timestep while paused |
| `M` / **Switch Map** button | Cycle between `Industrial Bulkhead` and `Dual Bottleneck Course` |
| `1`, `2`, `3`, `4` or `+` / `-` | Set simulation speed (`0.5x`, `1x`, `2x`, `4x`) |
| `P` / **Path** toggle | Toggle shared A\* reference path & waypoints |
| `V` / **Sensors** toggle | Toggle obstacle proximity rays & corridor width scan lines |
| `T` / **Trails** toggle | Toggle robot & payload historical path trails |
| `G` / **Grid** toggle | Toggle metric floor grid |
| `Esc` / `Q` | Exit cleanly |

---

## Configuration Parameters (`core/config.py`)

- **World Size**: `24.0 m x 14.0 m` (`0.25 m` occupancy grid)
- **AMR Footprint**: `0.62 m x 0.48 m` (`v_max = 1.75 m/s`, `omega_max = 3.40 rad/s`)
- **Rigid Payload**: `1.60 m x 0.72 m` (strictly constant throughout mission)
- **Narrow Passage Width**: `1.90 m`
- **PID Gains**: Position `(Kp=2.60, Ki=0.12, Kd=0.18)`, Heading `(Kp=3.80, Ki=0.08, Kd=0.22)`
