# UR5e Path Planning: MuJoCo vs. Gazebo Performance Comparison

Comparative simulation study of a 6-DOF Universal Robots **UR5e** performing collision-free pick-and-place path planning over a central obstacle in **MuJoCo 4.1.0** and **Gazebo Jetty (ROS 2 Lyrical Luth)**.

## Project Scope
- **Task:** Pick-and-Place with optimized, collision-free trajectory over a `0.36 m` central wall.
- **IK Solver:** Damped Least-Squares Jacobian IK with nullspace elbow-up posture bias.
- **Trajectory:** 5th-order minimum-jerk polynomial blending across 8 waypoints.
- **Evaluation:** 20-trial robustness benchmark with ±2 cm random pick/place offsets.

## Repository Structure
- `scenes/ur5e_pick_place.xml` — Custom MJCF scene (pick pad, place pad, red obstacle wall, target cube).
- `run_pick_place.py` — Visualized single-run path planner with real-time metrics logging.
- `benchmark_20_trials.py` — 20-trial headless robustness benchmark script.
- `mujoco_metrics.csv` & `mujoco_20_trials.csv` — Logged MuJoCo performance data.
- `presentation_assets/` — Screenshots, demo recordings, and Excel summary.

## Benchmark Results

| Metric | MuJoCo (Single Visual) | MuJoCo (20-Trial Mean) | Gazebo Jetty |
| :--- | :---: | :---: | :---: |
| **Task Success Rate** | 1/1 (100%) | 19/20 (95.0%) | *In Progress* |
| **Mean Place Error** | 4.40 mm | 30.87 mm (4.33 mm passing) | *In Progress* |
| **Sim Duration** | 12.00 s | 12.00 s | *In Progress* |
| **Real-Time Factor (RTF)** | 1.00x | 301.9x (headless) | *In Progress* |
| **Mean Joint Jerk** | 6.47 rad/s³ | 26.11 rad/s³ (6.47 passing) | *In Progress* |
| **Obstacle Collisions** | 0 | 3,353 (Trial 12 IK outlier) | *In Progress* |
| **CPU / Peak RAM** | 72.7% / 477.2 MB | 199.6% / 208.4 MB | *In Progress* |

## Quick Start (MuJoCo)
1. Clone DeepMind Menagerie inside the repo:
   `git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie.git`
2. Copy the custom scene into the UR5e folder:
   `cp scenes/ur5e_pick_place.xml mujoco_menagerie/universal_robots_ur5e/`
3. Run the visualized demo or 20-trial benchmark:
   `python3 run_pick_place.py` or `python3 benchmark_20_trials.py`
