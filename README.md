# UR5e Path Planning: MuJoCo vs. Gazebo (ROS 2)

Comparative performance study of a 6-DOF **Universal Robots UR5e** manipulator performing an obstacle-avoiding pick-and-place task across two physics simulators: **MuJoCo** and **Gazebo Jetty (ROS 2 Lyrical)**.

## System Environment
* **OS:** Ubuntu 26.04.1 LTS
* **Simulator 1:** MuJoCo (Python, Damped Least-Squares Jacobian IK + 5th-order minimum-jerk trajectory)
* **Simulator 2:** Gazebo Jetty (`10.7.0`) + ROS 2 Lyrical (`ur_simulation_gz`, `ur_description`, `gz_ros2_control`)
* **Task:** Pick-and-place of a `0.05 m` target cube from the green pick pad (`0.45, -0.30`) to the blue place pad (`0.45, 0.30`) while clearing a `0.36 m` tall central obstacle wall (`0.45, 0.00`).

## Project Progress
- [x] **Day 1 — MuJoCo Setup & Benchmarking:** Built custom MJCF scene (`scenes/ur5e_pick_place.xml`), implemented IK + minimum-jerk planner (`run_pick_place.py`), and completed 20-trial perturbation benchmark (`benchmark_20_trials.py`).
- [x] **Day 2 — Gazebo Setup & Scene Alignment:** Spawned UR5e in Gazebo Jetty & RViz2, verified `/joint_trajectory_controller/joint_trajectory` motion, and spawned the matching obstacle scene (`scenes/gazebo_obstacle_scene.sdf`).
- [x] **Day 3 — Gazebo Pick-and-Place Benchmark:** Executed matching 12.0s collision-free minimum-jerk trajectory (`run_gazebo_pick_place.py`) and logged all 6 rubric metrics for side-by-side comparison.

## Benchmark Results (MuJoCo vs. Gazebo)

| Metric | MuJoCo (Visual) | MuJoCo (Headless, 20 Trials) | Gazebo Jetty (ROS 2) |
| :--- | :--- | :--- | :--- |
| **Task Success Rate** | 100% (1/1) | 95.0% (19/20) | 100% (PASS, 0.0000 rad err) |
| **Task Duration (Sim / Wall)** | 12.00 s / 11.99 s | 12.00 s / 0.04 s | 12.00 s / 12.00 s |
| **CPU / Peak RAM** | 72.7% / 477.2 MB | 199.6% / 208.4 MB | 140.3% / 933.1 MB |
| **Motion Smoothness (Mean Jerk)** | 6.47 rad/s³ | 6.47 rad/s³ | 57.44 rad/s³ |
| **Physics Stability** | 0 collisions | 0 collisions (19 pass; Trial 12 IK outlier) | 0 collisions |
| **Real-Time Factor (RTF)** | 1.00x | 301.9x | 1.00x |

## Gazebo Scene Preview
![UR5e Gazebo Pick-and-Place Scene](assets/gazebo_ur5e_scene.png)

## How to Reproduce

### 1. MuJoCo
    source ~/mujoco_env/bin/activate
    python3 run_pick_place.py
    python3 benchmark_20_trials.py

### 2. Gazebo (ROS 2 Lyrical)
**Terminal 1 — Launch UR5e in Gazebo & RViz2:**

    source /opt/ros/lyrical/setup.bash
    ros2 launch ur_simulation_gz ur_sim_control.launch.py ur_type:=ur5e

**Terminal 2 — Spawn Matching Obstacle Scene:**

    gz service -s /world/empty/create \
      --reqtype gz.msgs.EntityFactory \
      --reptype gz.msgs.Boolean \
      --timeout 5000 \
      --req "sdf_filename: \"$PWD/scenes/gazebo_obstacle_scene.sdf\", name: \"pick_place_scene\""

**Terminal 2 — Run Pick-and-Place Benchmark:**

    python3 run_gazebo_pick_place.py
