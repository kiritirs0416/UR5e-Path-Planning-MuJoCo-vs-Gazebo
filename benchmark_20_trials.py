import csv, time
import numpy as np
import mujoco
from run_pick_place import MODEL_PATH, solve_ik, min_jerk_blend

NUM_TRIALS = 20
model = mujoco.MjModel.from_xml_path(MODEL_PATH)
site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
wall_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "obstacle_wall")
cube_id = model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_cube")]
q_home = np.array([0.0, -1.5708, 1.5708, -1.5708, -1.5708, 0.0])
dt = model.opt.timestep
rng = np.random.default_rng(42)
results = []

print(f"Running {NUM_TRIALS} headless MuJoCo trials...")
for t in range(NUM_TRIALS):
    data = mujoco.MjData(model)
    data.qpos[:6] = data.ctrl[:6] = q_home
    pick_xy = np.array([0.45, -0.35]) + rng.uniform(-0.02, 0.02, 2)
    place_xy = np.array([0.45, 0.35]) + rng.uniform(-0.02, 0.02, 2)
    data.mocap_pos[cube_id] = [pick_xy[0], pick_xy[1], 0.05]
    mujoco.mj_forward(model, data)

    wps = [
        ([pick_xy[0], pick_xy[1], 0.48], False), ([pick_xy[0], pick_xy[1], 0.09], False),
        ([pick_xy[0], pick_xy[1], 0.52], True),  ([0.45, 0.00, 0.52], True),
        ([place_xy[0], place_xy[1], 0.52], True), ([place_xy[0], place_xy[1], 0.09], True),
        ([place_xy[0], place_xy[1], 0.48], False),
    ]
    traj, carry, q_curr = [], [], q_home.copy()
    steps = int(1.5 / dt)
    for pos, c_flag in wps:
        q_tgt = solve_ik(model, data, site_id, np.array(pos), q_curr)
        traj.append(min_jerk_blend(q_curr, q_tgt, steps))
        carry.extend([c_flag] * steps)
        q_curr = q_tgt
    traj.append(min_jerk_blend(q_curr, q_home, steps))
    carry.extend([False] * steps)
    traj = np.vstack(traj)

    n = len(traj)
    qvel, err, col = np.zeros((n, 6)), np.zeros(n), 0
    t0 = time.perf_counter()
    for i in range(n):
        data.ctrl[:6] = traj[i]
        mujoco.mj_step(model, data)
        if carry[i]:
            data.mocap_pos[cube_id] = data.site_xpos[site_id] - [0.0, 0.0, 0.04]
        qvel[i] = data.qvel[:6]
        err[i] = np.linalg.norm(traj[i] - data.qpos[:6])
        for c in range(data.ncon):
            if data.contact[c].geom1 == wall_id or data.contact[c].geom2 == wall_id:
                col += 1
    wall_s = time.perf_counter() - t0
    sim_s = n * dt
    jerk = float(np.mean(np.linalg.norm(np.diff(np.diff(qvel, axis=0) / dt, axis=0) / dt, axis=1)))
    p_err = float(np.linalg.norm(data.mocap_pos[cube_id][:2] - place_xy) * 1000.0)
    ok = (p_err < 50.0) and (col == 0)
    results.append({
        "Trial": t + 1, "Success": ok, "Place_Err_mm": round(p_err, 2),
        "Sim_s": round(sim_s, 2), "Wall_s": round(wall_s, 4), "Max_RTF": round(sim_s / wall_s, 1),
        "Track_Err_rad": round(float(np.mean(err)), 5), "Jerk": round(jerk, 2), "Collisions": col
    })
    print(f"Trial {t+1:02d}/20: {'PASS' if ok else 'FAIL'} | Err: {p_err:4.1f} mm | Jerk: {jerk:5.2f} | Col: {col} | RTF: {sim_s/wall_s:5.1f}x")

with open("mujoco_20_trials.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=results[0].keys())
    w.writeheader()
    w.writerows(results)

passed = sum(r["Success"] for r in results)
print("\n========== MUJOCO 20-TRIAL SUMMARY ==========")
print(f"Success Rate:      {passed}/{NUM_TRIALS} ({100*passed/NUM_TRIALS:.1f}%)")
print(f"Mean Place Error:  {np.mean([r['Place_Err_mm'] for r in results]):.2f} mm")
print(f"Mean Max RTF:      {np.mean([r['Max_RTF'] for r in results]):.1f}x")
print(f"Mean Joint Jerk:   {np.mean([r['Jerk'] for r in results]):.2f} rad/s^3")
print(f"Total Collisions:  {sum(r['Collisions'] for r in results)}")
print("=============================================")
print("Saved to ~/UR5e_Path_Planning_Task/mujoco_20_trials.csv")
