import csv
import os
import sys
import time
import numpy as np
import mujoco
import mujoco.viewer

MODEL_PATH = "mujoco_menagerie/universal_robots_ur5e/ur5e_pick_place.xml"

def solve_ik(model, data, site_id, target_pos, q_init, max_iter=400, tol=1e-3):
    """Damped least-squares IK with nullspace bias to maintain an elbow-up posture."""
    d = mujoco.MjData(model)
    d.qpos[:6] = q_init.copy()
    mujoco.mj_forward(model, d)

    jacp = np.zeros((3, model.nv))
    damping = 1e-2

    for _ in range(max_iter):
        err = target_pos - d.site_xpos[site_id]
        if np.linalg.norm(err) < tol:
            break
        mujoco.mj_jacSite(model, d, jacp, None, site_id)
        J = jacp[:, :6]
        J_pinv = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(3), np.eye(3))
        dq_task = J_pinv @ err

        # Nullspace bias keeps shoulder raised and elbow-up while shoulder_pan moves freely
        q_elbow_up = np.array([d.qpos[0], -1.4, 1.5, -1.6, -1.57, 0.0])
        N = np.eye(6) - J_pinv @ J
        dq_null = 0.15 * (q_elbow_up - d.qpos[:6])

        d.qpos[:6] += 0.5 * (dq_task + N @ dq_null)
        mujoco.mj_forward(model, d)

    return d.qpos[:6].copy()

def min_jerk_blend(q_start, q_end, steps):
    """5th-order minimum-jerk polynomial trajectory between two joint configurations."""
    t = np.linspace(0.0, 1.0, steps)
    s = 10 * t**3 - 15 * t**4 + 6 * t**5
    return q_start + np.outer(s, (q_end - q_start))

def main():
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)

    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
    wall_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "obstacle_wall")
    cube_mocap_id = model.body_mocapid[
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_cube")
    ]

    # Clean upright elbow-up home pose
    q_home = np.array([0.0, -1.5708, 1.5708, -1.5708, -1.5708, 0.0])
    data.qpos[:6] = q_home
    data.ctrl[:6] = q_home
    mujoco.mj_forward(model, data)

    # Waypoints with high elbow-up clearance over the 0.36m red wall
    waypoints = [
        ("Pre-Pick",   np.array([0.45, -0.35, 0.48]), False, 1.5),
        ("Pick",       np.array([0.45, -0.35, 0.09]), False, 1.5),
        ("Lift",       np.array([0.45, -0.35, 0.52]), True,  1.5),
        ("Over-Wall",  np.array([0.45,  0.00, 0.52]), True,  1.5),
        ("Pre-Place",  np.array([0.45,  0.35, 0.52]), True,  1.5),
        ("Place",      np.array([0.45,  0.35, 0.09]), True,  1.5),
        ("Post-Place", np.array([0.45,  0.35, 0.48]), False, 1.5),
    ]

    dt = model.opt.timestep
    full_traj = []
    carry_flags = []
    q_curr = q_home.copy()

    print("Planning collision-free minimum-jerk trajectory...")
    for name, pos, carrying, duration in waypoints:
        q_target = solve_ik(model, data, site_id, pos, q_curr)
        steps = int(duration / dt)
        segment = min_jerk_blend(q_curr, q_target, steps)
        full_traj.append(segment)
        carry_flags.extend([carrying] * steps)
        q_curr = q_target

    # Return smoothly to home
    ret_steps = int(1.5 / dt)
    full_traj.append(min_jerk_blend(q_curr, q_home, ret_steps))
    carry_flags.extend([False] * ret_steps)

    trajectory = np.vstack(full_traj)
    total_steps = len(trajectory)

    wall_collisions = 0
    qvel_history = []
    tracking_errors = []
    render_every = max(1, int(round((1.0 / 60.0) / dt)))

    print(f"Trajectory ready ({total_steps} steps). Launching MuJoCo viewer...")
    wall_start = time.perf_counter()

    with mujoco.viewer.launch_passive(model, data) as viewer:
        for i in range(total_steps):
            if not viewer.is_running():
                break

            data.ctrl[:6] = trajectory[i]
            mujoco.mj_step(model, data)

            if carry_flags[i]:
                ee_pos = data.site_xpos[site_id].copy()
                data.mocap_pos[cube_mocap_id] = ee_pos - np.array([0.0, 0.0, 0.04])

            qvel_history.append(data.qvel[:6].copy())
            tracking_errors.append(np.linalg.norm(trajectory[i] - data.qpos[:6]))

            for c in range(data.ncon):
                con = data.contact[c]
                if con.geom1 == wall_geom_id or con.geom2 == wall_geom_id:
                    wall_collisions += 1

            if i % render_every == 0:
                viewer.sync()
                sim_time = (i + 1) * dt
                wall_elapsed = time.perf_counter() - wall_start
                if sim_time > wall_elapsed:
                    time.sleep(sim_time - wall_elapsed)

        viewer.sync()
        time.sleep(1.5)

    wall_duration = time.perf_counter() - wall_start - 1.5
    sim_duration = total_steps * dt
    rtf = sim_duration / wall_duration if wall_duration > 0 else 0.0

    qvel_arr = np.array(qvel_history)
    qacc = np.diff(qvel_arr, axis=0) / dt
    qjerk = np.diff(qacc, axis=0) / dt
    mean_jerk = float(np.mean(np.linalg.norm(qjerk, axis=1)))
    mean_track_err = float(np.mean(tracking_errors))

    final_cube_pos = data.mocap_pos[cube_mocap_id]
    place_err = float(np.linalg.norm(final_cube_pos[:2] - np.array([0.45, 0.35])))
    success = (place_err < 0.05) and (wall_collisions == 0)

    print("\n========== MUJOCO PATH PLANNING METRICS ==========")
    print(f"Task Success:          {'PASS' if success else 'FAIL'} (Place error: {place_err*1000:.1f} mm)")
    print(f"Simulated Duration:    {sim_duration:.2f} s")
    print(f"Wall-Clock Duration:   {wall_duration:.2f} s")
    print(f"Real-Time Factor:      {rtf:.2f}x")
    print(f"Mean Tracking Error:   {mean_track_err:.4f} rad")
    print(f"Mean Joint Jerk:       {mean_jerk:.2f} rad/s^3 (Smoothness)")
    print(f"Obstacle Collisions:   {wall_collisions} (Physics Stability)")
    print("==================================================")

    with open("mujoco_metrics.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Simulator", "Success", "Sim_Duration_s", "Wall_Duration_s",
            "RTF", "Mean_Track_Err_rad", "Mean_Joint_Jerk", "Obstacle_Collisions"
        ])
        writer.writerow([
            "MuJoCo", success, round(sim_duration, 3), round(wall_duration, 3),
            round(rtf, 3), round(mean_track_err, 5), round(mean_jerk, 2), wall_collisions
        ])
    print("Metrics saved to ~/UR5e_Path_Planning_Task/mujoco_metrics.csv")
    sys.stdout.flush()
    os._exit(0)

if __name__ == "__main__":
    main()
