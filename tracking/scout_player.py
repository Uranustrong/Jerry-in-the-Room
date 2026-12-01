"""
Drive a Scout Mini along a Task 2 trajectory (robot_<mode>.csv) with ROS 1.

Runs on the robot's computer next to the Scout driver (scout_ros), which listens on /cmd_vel and publishes /odom:
  rosrun scout_bringup bringup_can2usb.bash   (first time ever: rosrun scout_bringup setup_can2usb.bash)
  roslaunch scout_bringup scout_mini_robot_base.launch
  python3 scout_player.py robot_world.csv --start 340 --end 400

What it does:
  1. Pre-flight check of the file: speed, turn rate, accelerations and the robot's footprint on the stage.
  2. Tells you where to place the robot (stage coordinates: X from the audience's left, Y from the audience
     towards the screen, heading 0 = facing +X, i.e. the robot's left side faces the screen).
  3. Enter starts a countdown; start the video at --start when it says GO.
  4. Follows the trajectory with scout_follower.Follower (feed-forward + corrections from /odom, latency
     compensation with --lead); the same follower is tested by floor_robot.execution_check.
  5. Stops (zero velocity) at the end, on Ctrl+C, if /odom is silent for --watchdog seconds, or if the robot's
     footprint (as estimated from odometry) leaves the stage.
  6. Writes the commanded and measured trajectory to --log for later comparison with the plan.

Wheel odometry of a skid-steer robot misjudges turns (wheel slip), so the heading drifts over long runs. For runs
much longer than a minute, give a gyro: --imu-topic /camera/imu (e.g. a RealSense D435i; --imu-axis picks the axis
that points up, '-y' for a forward-facing RealSense). The gyro bias is measured while the robot stands still.

--dry-run tests the file, the timing and the follower without ROS, on an ideal simulated robot.
"""
import argparse
import math
import sys
import threading
import time

import numpy as np

from scout_follower import Follower, Trajectory, wrap

ROBOT_LENGTH = 0.61
ROBOT_WIDTH = 0.58


def footprint_clearance(x, y, th, width, depth):
    c, s = np.abs(np.cos(th)), np.abs(np.sin(th))
    half_x = 0.5 * (ROBOT_LENGTH * c + ROBOT_WIDTH * s)
    half_y = 0.5 * (ROBOT_LENGTH * s + ROBOT_WIDTH * c)
    return np.minimum.reduce([x - half_x, width - x - half_x, y - half_y, depth - y - half_y])


def preflight(traj, args):
    """Check the trajectory against the limits and the stage; returns a list of problems (empty = fine)."""
    t = traj.t
    acc = np.gradient(traj.v, t)
    alpha = np.gradient(traj.w, t)
    clear = footprint_clearance(traj.x, traj.y, traj.th, args.stage_width, args.stage_depth)
    print(f"Trajectory {t[0]:.2f}-{t[-1]:.2f} s ({t[-1] - t[0]:.1f} s, {len(t)} rows)")
    print(f"  max speed {np.abs(traj.v).max():.2f} m/s, max turn rate {np.abs(traj.w).max():.2f} rad/s, "
          f"max acceleration {np.abs(acc).max():.2f} m/s^2, closest to the stage edge {clear.min() * 100:.0f} cm")
    problems = []
    tol = 1.05
    if np.abs(traj.v).max() > tol * args.v_max:
        problems.append(f"speed above --v-max {args.v_max} m/s")
    if np.abs(traj.w).max() > tol * args.w_max:
        problems.append(f"turn rate above --w-max {args.w_max} rad/s")
    if np.abs(acc).max() > 1.5 * args.a_max:
        problems.append(f"acceleration above 1.5 x --a-max {args.a_max} m/s^2")
    if np.abs(alpha).max() > 1.5 * args.alpha_max:
        problems.append(f"angular acceleration above 1.5 x --alpha-max {args.alpha_max} rad/s^2")
    if clear.min() < 0:
        problems.append("the planned footprint leaves the stage (check --stage-width / --stage-depth)")
    if abs(traj.v[0]) > 1e-3 or abs(traj.w[0]) > 1e-3:
        problems.append("the trajectory does not start at rest (use the time range of a whole run)")
    return problems


class PoseEstimate:
    """Stage pose from /odom (and optionally a gyro), relative to where the robot stood at the start."""

    def __init__(self, start_pose):
        self.start = start_pose
        self.origin = None  # odom pose at the start
        self.odom = None
        self.stamp = None
        self.gyro_heading = None
        self.speed = 0.0  # forward speed reported by /odom
        self.lock = threading.Lock()

    def on_odom(self, x, y, yaw):
        with self.lock:
            if self.origin is None:
                self.origin = (x, y, yaw)
            self.odom = (x, y, yaw)
            self.stamp = time.monotonic()

    def reset(self):
        """The robot's pose right now is the start pose."""
        with self.lock:
            self.origin = self.odom
            if self.gyro_heading is not None:
                self.gyro_heading = 0.0

    def get(self):
        """(x, y, heading) on the stage, or None before the first /odom message."""
        with self.lock:
            if self.odom is None:
                return None
            ox, oy, oyaw = self.origin
            dx, dy = self.odom[0] - ox, self.odom[1] - oy
            # odometry displacement in the robot's start frame, then into stage coordinates
            fx = math.cos(oyaw) * dx + math.sin(oyaw) * dy
            fy = -math.sin(oyaw) * dx + math.cos(oyaw) * dy
            sx, sy, sth = self.start
            x = sx + math.cos(sth) * fx - math.sin(sth) * fy
            y = sy + math.sin(sth) * fx + math.cos(sth) * fy
            heading = sth + wrap(self.odom[2] - oyaw)
            if self.gyro_heading is not None:
                heading = sth + self.gyro_heading
            return x, y, heading


def run_ros(traj, args):
    import rospy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry

    rospy.init_node("jerry_player", disable_signals=True)
    pub = rospy.Publisher("/cmd_vel", Twist, queue_size=1)
    est = PoseEstimate(traj.start_pose)

    def on_odom(msg):
        q = msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        est.on_odom(msg.pose.pose.position.x, msg.pose.pose.position.y, yaw)
        est.speed = msg.twist.twist.linear.x

    rospy.Subscriber("/odom", Odometry, on_odom, queue_size=1)
    gyro = {"bias": None, "samples": [], "last": None, "heading": 0.0, "running": False}
    if args.imu_topic:
        from sensor_msgs.msg import Imu
        sign = -1.0 if args.imu_axis.startswith("-") else 1.0
        axis = args.imu_axis[-1]

        def on_imu(msg):
            rate = sign * getattr(msg.angular_velocity, axis)
            now = msg.header.stamp.to_sec() or time.monotonic()
            if not gyro["running"]:
                gyro["samples"].append(rate)
            elif gyro["last"] is not None:
                gyro["heading"] += (rate - gyro["bias"]) * (now - gyro["last"])
                est.gyro_heading = gyro["heading"]
            gyro["last"] = now

        rospy.Subscriber(args.imu_topic, Imu, on_imu, queue_size=50)

    def send(v, w):
        msg = Twist()
        msg.linear.x, msg.angular.z = v, w
        pub.publish(msg)

    def stop():
        for _ in range(5):
            send(0.0, 0.0)
            time.sleep(0.02)

    print("Waiting for /odom ...")
    while est.get() is None and not rospy.is_shutdown():
        time.sleep(0.05)
    if args.measure_lead:
        measure_lead(send, stop, est, args)
        return
    if args.imu_topic:
        print("Measuring the gyro bias (keep the robot still for 2 s) ...")
        gyro["samples"].clear()
        time.sleep(2.0)
        if not gyro["samples"]:
            sys.exit(f"No messages on {args.imu_topic}")
        gyro["bias"] = float(np.mean(gyro["samples"]))
        gyro["running"] = True
    input("Press Enter to start the countdown ...")
    gyro["heading"] = 0.0
    est.reset()
    for k in range(args.countdown, 0, -1):
        print(f"  {k} ...")
        time.sleep(1.0)
    print(f"GO: start the video at {fmt_time(traj.t[0])}")
    follower = Follower(traj, v_max=args.v_max, w_max=args.w_max, a_max=args.a_max, alpha_max=args.alpha_max,
                        lead=args.lead, closed_loop=not args.open_loop)
    log = open(args.log, "w") if args.log else None
    if log:
        log.write("time_s,plan_x_m,plan_y_m,plan_heading_rad,est_x_m,est_y_m,est_heading_rad,cmd_v_ms,cmd_w_rads\n")
    t0_wall = time.monotonic()
    period = 1.0 / args.rate
    reason = "end of the trajectory"
    try:
        while not rospy.is_shutdown():
            t = traj.t[0] + time.monotonic() - t0_wall
            if t > traj.t[-1]:
                break
            if time.monotonic() - est.stamp > args.watchdog:
                reason = f"no /odom for {args.watchdog} s"
                break
            pose = est.get()
            if footprint_clearance(pose[0], pose[1], pose[2], args.stage_width, args.stage_depth) < -args.fence:
                reason = "the robot (estimated from odometry) left the stage"
                break
            v, w = follower.command(t, pose, period)
            send(v, w)
            if log:
                px, py, pth, _, _ = traj.at(t)
                log.write(f"{t:.3f},{px:.3f},{py:.3f},{pth:.3f},{pose[0]:.3f},{pose[1]:.3f},{pose[2]:.3f},"
                          f"{v:.3f},{w:.3f}\n")
            time.sleep(max(0.0, period - (time.monotonic() - t0_wall - (t - traj.t[0]))))
    except KeyboardInterrupt:
        reason = "Ctrl+C"
    finally:
        stop()
        if log:
            log.close()
    print(f"Stopped: {reason}")


def measure_lead(send, stop, est, args, speed=0.3, step_s=1.2):
    """
    Measure the robot's reaction time for --lead: four short speed steps (forward, back, forward, back; about
    0.35 m each, so the robot ends where it started) and the time until /odom reports 63 % of the commanded speed
    (command latency + motor response).
    """
    input("Lead measurement: the robot drives about 0.4 m forwards and backwards. Press Enter when clear ...")
    delays = []
    for direction in (1, -1, 1, -1):
        t0 = time.monotonic()
        reached = None
        while time.monotonic() - t0 < step_s:
            send(direction * speed, 0.0)
            if reached is None and direction * est.speed >= 0.63 * speed:
                reached = time.monotonic() - t0
            time.sleep(0.01)
        stop()
        time.sleep(1.0)
        print(f"  step {'forwards' if direction > 0 else 'backwards'}: "
              f"{'%.2f s' % reached if reached is not None else 'no response'}")
        if reached is not None:
            delays.append(reached)
    if not delays:
        sys.exit("The robot did not respond: check the driver and /odom")
    print(f"Reaction time {np.median(delays):.2f} s: run with --lead {np.median(delays):.2f}")
    return float(np.median(delays))


def run_dry(traj, args):
    """Follow the trajectory on an ideal simulated robot (no ROS), as fast as possible."""
    follower = Follower(traj, v_max=args.v_max, w_max=args.w_max, a_max=args.a_max, alpha_max=args.alpha_max,
                        lead=0.0, closed_loop=not args.open_loop)
    x, y, th = traj.start_pose
    dt = 1.0 / args.rate
    worst = 0.0
    for t in np.arange(traj.t[0], traj.t[-1], dt):
        v, w = follower.command(t, (x, y, th), dt)
        x += v * math.cos(th + 0.5 * w * dt) * dt
        y += v * math.sin(th + 0.5 * w * dt) * dt
        th += w * dt
        px, py, _, _, _ = traj.at(t + dt)
        worst = max(worst, math.hypot(px - x, py - y))
    print(f"Dry run: largest distance from the plan {worst * 100:.1f} cm (ideal robot)")


def fmt_time(s):
    m, s = divmod(s, 60)
    return f"{int(m)}:{s:04.1f}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv", help="robot_<mode>.csv from a Task 2 variant")
    p.add_argument("--start", type=float, default=None, help="video time (s) to start at (default: file start)")
    p.add_argument("--end", type=float, default=None, help="video time (s) to stop at (default: file end)")
    p.add_argument("--lead", type=float, default=0.25,
                   help="look-ahead in seconds: command latency + motor response (measure it on your robot)")
    p.add_argument("--open-loop", action="store_true", help="replay the velocities without odometry corrections")
    p.add_argument("--rate", type=float, default=50.0, help="command rate in Hz")
    p.add_argument("--stage-width", type=float, default=3.0)
    p.add_argument("--stage-depth", type=float, default=2.0)
    p.add_argument("--fence", type=float, default=0.0,
                   help="how far (m) the estimated footprint may cross the stage edge before stopping")
    p.add_argument("--v-max", type=float, default=1.0)
    p.add_argument("--a-max", type=float, default=1.5, help="acceleration limit (Task 3 gestures use up to 1.5 m/s^2)")
    p.add_argument("--w-max", type=float, default=2.0)
    p.add_argument("--alpha-max", type=float, default=8.0, help="angular acceleration limit (Task 3 gestures use up to 8)")
    p.add_argument("--watchdog", type=float, default=0.3, help="stop if /odom is silent this long (s)")
    p.add_argument("--countdown", type=int, default=3, help="seconds of countdown after Enter")
    p.add_argument("--imu-topic", default=None, help="sensor_msgs/Imu topic for the heading (e.g. /camera/imu)")
    p.add_argument("--imu-axis", default="z", choices=["x", "y", "z", "-x", "-y", "-z"],
                   help="gyro axis that points up (RealSense facing forward: -y)")
    p.add_argument("--log", default="player_log.csv", help="CSV log of plan, estimate and commands ('' = none)")
    p.add_argument("--dry-run", action="store_true", help="no ROS: follow the file on an ideal simulated robot")
    p.add_argument("--measure-lead", action="store_true",
                   help="measure the robot's reaction time for --lead (short drives forwards and backwards)")
    p.add_argument("--force", action="store_true", help="run even if the pre-flight check finds problems")
    args = p.parse_args()

    traj = Trajectory.load(args.csv, args.start, args.end)
    problems = preflight(traj, args)
    for msg in problems:
        print(f"  PROBLEM: {msg}")
    if problems and not args.force:
        sys.exit("Pre-flight check failed (use --force to run anyway)")
    x, y, th = traj.start_pose
    print(f"Place the robot at X = {x:.2f} m (from the audience's left), Y = {y:.2f} m (from the audience), "
          f"heading {math.degrees(th):.0f} deg (0 = facing the audience's right, parallel to the screen)")
    if args.dry_run:
        run_dry(traj, args)
    else:
        run_ros(traj, args)


if __name__ == "__main__":
    main()
