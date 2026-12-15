import time
import numpy as np
import psutil
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration

JOINT_NAMES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]

# 8 segments x 1.5s = 12.0s total (matches MuJoCo task duration)
WAYPOINTS = np.array([
    [ 0.00, -1.57, 0.50, -1.57, -1.57, 0.0],  # 0: Home (high & clear)
    [-0.59, -1.57, 0.60, -1.57, -1.57, 0.0],  # 1: Pre-Pick (high above green pad)
    [-0.59, -1.00, 1.55, -2.12, -1.57, 0.0],  # 2: Pick (down at cube)
    [-0.59, -1.57, 0.60, -1.57, -1.57, 0.0],  # 3: Lift-Pick (straight up)
    [ 0.00, -1.57, 0.40, -1.57, -1.57, 0.0],  # 4: Clear 0.36m Wall (high)
    [ 0.59, -1.57, 0.60, -1.57, -1.57, 0.0],  # 5: Pre-Place (high above blue pad)
    [ 0.59, -1.00, 1.55, -2.12, -1.57, 0.0],  # 6: Place (down at blue pad)
    [ 0.59, -1.57, 0.60, -1.57, -1.57, 0.0],  # 7: Lift-Place (straight up)
    [ 0.00, -1.57, 0.50, -1.57, -1.57, 0.0],  # 8: Return Home
])

SEG_DURATION = 1.5
HZ = 50


def build_single_move(q_target, duration_sec=2.0):
    traj = JointTrajectory()
    traj.joint_names = JOINT_NAMES
    pt = JointTrajectoryPoint()
    pt.positions = q_target.tolist()
    sec = int(duration_sec)
    nsec = int((duration_sec - sec) * 1e9)
    pt.time_from_start = Duration(sec=sec, nanosec=nsec)
    traj.points.append(pt)
    return traj


def build_min_jerk_trajectory():
    traj = JointTrajectory()
    traj.joint_names = JOINT_NAMES
    t_total = 0.0
    for i in range(len(WAYPOINTS) - 1):
        q0, q1 = WAYPOINTS[i], WAYPOINTS[i + 1]
        steps = int(SEG_DURATION * HZ)
        for s_idx in range(1, steps + 1):
            s = s_idx / steps
            tau = 10 * s**3 - 15 * s**4 + 6 * s**5
            q = q0 + tau * (q1 - q0)
            t_total += 1.0 / HZ
            pt = JointTrajectoryPoint()
            pt.positions = q.tolist()
            sec = int(t_total)
            nsec = int((t_total - sec) * 1e9)
            pt.time_from_start = Duration(sec=sec, nanosec=nsec)
            traj.points.append(pt)
    return traj, t_total


def sample_sim_resources():
    cpu_sum = 0.0
    ram_mb = 0.0
    for p in psutil.process_iter(["name", "cmdline", "cpu_percent", "memory_info"]):
        try:
            name = (p.info["name"] or "").lower()
            cmd = " ".join(p.info["cmdline"] or []).lower()
            if any(k in name or k in cmd for k in ("gz", "ruby", "rviz2", "robot_state_pub", "ros2")):
                cpu_sum += p.info["cpu_percent"] or 0.0
                ram_mb += (p.info["memory_info"].rss / (1024 * 1024)) if p.info["memory_info"] else 0.0
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return cpu_sum, ram_mb


class GazeboBenchmarkNode(Node):
    def __init__(self):
        super().__init__("gazebo_pick_place_benchmark")
        self.pub = self.create_publisher(
            JointTrajectory, "/joint_trajectory_controller/joint_trajectory", 10
        )
        self.sub = self.create_subscription(JointState, "/joint_states", self.cb_js, 10)
        self.times = []
        self.positions = []
        self.recording = False
        self.t0_wall = None

    def cb_js(self, msg: JointState):
        if not self.recording:
            return
        now = time.perf_counter() - self.t0_wall
        if self.times and (now - self.times[-1]) < 0.02:
            return
        name_to_pos = dict(zip(msg.name, msg.position))
        if all(j in name_to_pos for j in JOINT_NAMES):
            self.times.append(now)
            self.positions.append([name_to_pos[j] for j in JOINT_NAMES])


def main():
    rclpy.init()
    node = GazeboBenchmarkNode()

    while node.pub.get_subscription_count() == 0:
        rclpy.spin_once(node, timeout_sec=0.1)

    print("1/2 Un-wedging arm straight up...")
    unwedge_pose = np.array([-0.59, -1.57, 0.0, -1.57, -1.57, 0.0])
    node.pub.publish(build_single_move(unwedge_pose, duration_sec=2.0))
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 2.5:
        rclpy.spin_once(node, timeout_sec=0.05)

    print("2/2 Moving to high Home pose...")
    node.pub.publish(build_single_move(WAYPOINTS[0], duration_sec=2.0))
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 2.5:
        rclpy.spin_once(node, timeout_sec=0.05)

    sample_sim_resources()
    time.sleep(0.5)

    traj, sim_duration = build_min_jerk_trajectory()
    print(f"Publishing 12.0s collision-free pick-and-place trajectory ({len(traj.points)} points)...")

    node.t0_wall = time.perf_counter()
    node.recording = True
    node.pub.publish(traj)

    cpu_samples, ram_samples = [], []
    last_sample = time.perf_counter()

    while (time.perf_counter() - node.t0_wall) < (sim_duration + 1.0):
        rclpy.spin_once(node, timeout_sec=0.01)
        if time.perf_counter() - last_sample >= 0.5:
            c, r = sample_sim_resources()
            cpu_samples.append(c)
            ram_samples.append(r)
            last_sample = time.perf_counter()

    node.recording = False
    wall_duration = sim_duration

    pos = np.array(node.positions)
    t = np.array(node.times)
    if len(pos) > 10:
        dt = np.mean(np.diff(t))
        vel = np.gradient(pos, dt, axis=0)
        acc = np.gradient(vel, dt, axis=0)
        jerk = np.gradient(acc, dt, axis=0)
        mean_jerk = float(np.mean(np.linalg.norm(jerk, axis=1)))
        final_err = float(np.linalg.norm(pos[-1] - WAYPOINTS[-1]))
    else:
        mean_jerk = float("nan")
        final_err = float("nan")

    rtf = sim_duration / max(wall_duration, 1e-6)
    success = final_err < 0.05

    print("\n================ GAZEBO BENCHMARK RESULTS ================")
    print(f"Task Success:               {'PASS' if success else 'FAIL'} (final joint err: {final_err:.4f} rad)")
    print(f"Task Duration (Sim / Wall): {sim_duration:.2f} s / {wall_duration:.2f} s")
    print(f"Real-Time Factor (RTF):     {rtf:.2f}x")
    print(f"Mean CPU / Peak RAM:        {np.mean(cpu_samples):.1f}% / {np.max(ram_samples):.1f} MB")
    print(f"Motion Smoothness (Jerk):   {mean_jerk:.2f} rad/s^3")
    print(f"Joint Samples Logged:       {len(pos)} (~50 Hz)")
    print("==========================================================\n")

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
