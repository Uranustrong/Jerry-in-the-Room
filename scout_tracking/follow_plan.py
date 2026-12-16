"""Follow a timed SCOUT MINI trajectory using ROS 2 odometry."""

import argparse
from bisect import bisect_right
import csv
from dataclasses import dataclass
import math
from pathlib import Path
import sys
import time

from playback_sync import PlaybackReceiver, port_number, sync_log


def wrap(angle):
    return math.remainder(angle, math.tau)


@dataclass(frozen=True)
class Reference:
    t: float
    x: float
    y: float
    yaw: float
    v: float
    w: float


class Plan:
    columns = ("time_s", "x_m", "y_m", "heading_rad", "v_ms", "w_rads")

    def __init__(self, path):
        self.rows = []
        with open(path, newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)
            if not set(self.columns).issubset(reader.fieldnames or []):
                raise ValueError(f"CSV must include {', '.join(self.columns)}")
            for row in reader:
                try:
                    values = [float(row[column]) for column in self.columns]
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"invalid trajectory at CSV line {reader.line_num}") from exc
                if not all(map(math.isfinite, values)):
                    raise ValueError(f"non-finite trajectory at CSV line {reader.line_num}")
                t = values[0]
                if t < 0 or (self.rows and t <= self.rows[-1].t):
                    raise ValueError("time_s must be nonnegative and strictly increasing")
                self.rows.append(Reference(*values))
        if len(self.rows) < 2:
            raise ValueError("the plan must contain at least two samples")
        self.times = [row.t for row in self.rows]
        self.duration = self.times[-1] - self.times[0]

    def sample(self, elapsed):
        t = min(self.times[-1], max(self.times[0], self.times[0] + elapsed))
        index = min(bisect_right(self.times, t) - 1, len(self.rows) - 2)
        first, second = self.rows[index:index + 2]
        fraction = (t - first.t) / (second.t - first.t)

        def lerp(a, b):
            return a + fraction * (b - a)

        return Reference(
            t, lerp(first.x, second.x), lerp(first.y, second.y),
            wrap(wrap(first.yaw) + fraction * wrap(wrap(second.yaw) - wrap(first.yaw))),
            lerp(first.v, second.v), lerp(first.w, second.w),
        )


def stage_pose(odom_pose, odom_start, stage_start):
    """Align the odom start pose to the first pose in the stage plan."""
    x, y, yaw = odom_pose
    x0, y0, yaw0 = odom_start
    angle = wrap(stage_start.yaw - yaw0)
    c, s = math.cos(angle), math.sin(angle)
    return (stage_start.x + c * (x - x0) - s * (y - y0),
            stage_start.y + s * (x - x0) + c * (y - y0),
            wrap(yaw + angle))


def tracking_command(ref, pose):
    """Return signed velocity commands and pose errors for a skid-steer base."""
    x, y, yaw = pose
    dx, dy = ref.x - x, ref.y - y
    c, s = math.cos(yaw), math.sin(yaw)
    forward_error = c * dx + s * dy
    lateral_error = -s * dx + c * dy
    yaw_error = wrap(ref.yaw - yaw)
    v = ref.v * math.cos(yaw_error) + 1.8 * forward_error
    w = ref.w + 5.0 * ref.v * lateral_error + 3.0 * yaw_error
    return v, w, math.hypot(dx, dy), yaw_error


def limit(value, maximum):
    return max(-maximum, min(maximum, value))


def positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return number


CONTROL_LOG_COLUMNS = (
    "session", "seq", "video_time_s", "video_state", "poll_unix_ns", "decision_unix_ns",
    "poll_to_decision_ms", "event", "published", "command_v_m_s", "command_w_rad_s",
    "ref_x_m", "ref_y_m", "ref_yaw_rad", "odom_x_m", "odom_y_m", "odom_yaw_rad",
    "odom_v_m_s", "odom_w_rad_s", "odom_stamp_ros_ns",
)


def run_ros(args, plan, log):
    import rclpy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from rclpy.clock import Clock, ClockType
    from rclpy.node import Node
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from rclpy.signals import SignalHandlerOptions

    playback = None

    class Follower(Node):
        def __init__(self):
            super().__init__("scout_plan_follower")
            self.publisher = self.create_publisher(Twist, args.cmd_topic, 1) if args.enable_motion else None
            qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                             reliability=ReliabilityPolicy.BEST_EFFORT)
            self.subscription = self.create_subscription(Odometry, args.odom_topic, self.on_odom, qos)
            self.timer = self.create_timer(1 / args.rate, self.step, clock=Clock(clock_type=ClockType.STEADY_TIME))
            self.pose = None
            self.odom_velocity = (None, None)
            self.odom_start = None
            self.frames = None
            self.stamp_ns = None
            self.last_odom = None
            self.started_at = None
            self.stop_at = None
            self.failed = False
            self.last_step = None
            self.last_log = 0.0
            self.v = self.w = 0.0
            self.get_logger().info(f"Waiting for fresh {args.odom_topic}; motion enabled={args.enable_motion}")

        def on_odom(self, msg):
            frames = (msg.header.frame_id, msg.child_frame_id)
            if self.odom_start is not None and frames != self.frames:
                self.stop("odometry frames changed during execution", failed=True)
                return
            if not all(frames):
                return
            stamp = msg.header.stamp
            stamp_ns = stamp.sec * 1_000_000_000 + stamp.nanosec
            if stamp_ns <= 0 or (self.stamp_ns is not None and stamp_ns <= self.stamp_ns):
                return
            age = (self.get_clock().now().nanoseconds - stamp_ns) / 1e9
            if not -0.05 <= age <= args.odom_timeout:
                return
            p, q = msg.pose.pose.position, msg.pose.pose.orientation
            if not all(map(math.isfinite, (p.x, p.y, q.x, q.y, q.z, q.w))):
                return
            norm = math.hypot(q.x, q.y, q.z, q.w)
            if norm < 1e-6 or not math.isfinite(norm):
                return
            x, y, z, w = (value / norm for value in (q.x, q.y, q.z, q.w))
            yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            self.pose = (p.x, p.y, yaw)
            if log is not None:
                twist = msg.twist.twist
                self.odom_velocity = (twist.linear.x, twist.angular.z)
            self.frames = frames
            self.stamp_ns = stamp_ns
            self.last_odom = time.monotonic()

        def publish(self, v=0.0, w=0.0):
            if self.publisher is not None:
                msg = Twist()
                msg.linear.x = v
                msg.angular.z = w
                self.publisher.publish(msg)

        def command(self, v, w, event):
            decision_ns = time.time_ns() if log is not None else None
            decision_monotonic = time.monotonic() if log is not None else None
            self.publish(v, w)
            if log is None:
                return
            packet = playback.latest
            sample = (packet.session, packet.seq, packet.position, packet.state,
                      playback.received_unix_ns, decision_ns,
                      (decision_monotonic - playback.received_at) * 1000) if packet is not None else (
                          None, None, None, None, None, decision_ns, None)
            if self.odom_start is not None and packet is not None:
                ref = plan.sample(packet.position)
                target = (ref.x, ref.y, ref.yaw)
                pose = stage_pose(self.pose, self.odom_start, plan.rows[0])
            else:
                target = pose = (None, None, None)
            log.writerow((*sample, event, int(self.publisher is not None), v, w,
                          *target, *pose, *self.odom_velocity, self.stamp_ns))

        def stop(self, reason, failed=False):
            if self.stop_at is None:
                self.stop_at = time.monotonic()
                self.failed = failed
                report = self.get_logger().error if failed else self.get_logger().info
                report(reason)
                self.command(0.0, 0.0, reason)
            else:
                self.publish()

        def step(self):
            now = time.monotonic()
            if self.stop_at is not None:
                self.publish()
                return
            fresh = (self.last_odom is not None and now - self.last_odom <= args.odom_timeout
                     and -0.05 <= (self.get_clock().now().nanoseconds - self.stamp_ns) / 1e9
                     <= args.odom_timeout)
            packet = None
            if playback is not None:
                if playback.received_at is not None and now - playback.received_at > args.sync_timeout:
                    if self.odom_start is not None:
                        self.stop("playback stream expired; trajectory aborted", failed=True)
                        return
                playback.poll(now, self.odom_start is not None, args.sync_timeout)
                if playback.fault:
                    self.stop(playback.fault, failed=True)
                    return
                packet = playback.latest
                if packet is None or now - playback.received_at > args.sync_timeout:
                    return
                if packet.state == "invalid":
                    self.stop("restart the playback sender after a seek or speed change", failed=True)
                    return

            if self.odom_start is None:
                if not fresh or (self.publisher is not None and self.publisher.get_subscription_count() == 0):
                    return
                if packet is not None and (packet.state != "paused" or packet.position > 0.10):
                    return
                self.odom_start = self.pose
                if playback is not None:
                    self.get_logger().info("Playback synchronized at start; ready to play")
                self.started_at = self.last_step = now
            if not fresh:
                self.stop("odometry expired; trajectory aborted", failed=True)
                return
            if self.publisher is not None and self.publisher.get_subscription_count() == 0:
                self.stop("velocity subscriber disconnected; trajectory aborted", failed=True)
                return
            if packet is not None and packet.state == "ended":
                self.stop("video ended")
                return
            if packet is not None and packet.state in ("paused", "waiting"):
                self.v = self.w = 0.0
                self.last_step = now
                self.command(0.0, 0.0, packet.state)
                return
            elapsed = packet.position if packet is not None else now - self.started_at
            ref = plan.sample(elapsed)
            pose = stage_pose(self.pose, self.odom_start, plan.rows[0])
            v, w, distance, yaw_error = tracking_command(ref, pose)
            if distance > args.max_error or abs(yaw_error) > args.max_yaw_error:
                self.stop(f"tracking error too large at {elapsed:.2f} s: "
                          f"{distance:.3f} m, {yaw_error:.3f} rad", failed=True)
                return
            if elapsed >= plan.duration:
                self.stop(f"trajectory end: position error {distance:.3f} m, yaw error {yaw_error:.3f} rad")
                return
            dt = min(now - self.last_step, 1 / args.rate)
            self.last_step = now
            self.v += limit(limit(v, args.max_v) - self.v, args.max_accel * dt)
            self.w += limit(limit(w, args.max_w) - self.w, args.max_yaw_accel * dt)
            self.command(self.v, self.w, "tracking")
            if now - self.last_log >= 1:
                self.last_log = now
                self.get_logger().info(f"t={elapsed:.2f}/{plan.duration:.2f} s "
                                       f"error={distance:.3f} m, {yaw_error:.3f} rad "
                                       f"command={self.v:.3f} m/s, {self.w:.3f} rad/s")

    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = None
    try:
        if args.sync_from:
            playback = PlaybackReceiver(args.sync_from, args.sync_port)
        node = Follower()
        while rclpy.ok() and (node.stop_at is None or time.monotonic() - node.stop_at < 0.3):
            rclpy.spin_once(node, timeout_sec=0.1)
        return int(node.failed)
    except KeyboardInterrupt:
        if node is not None:
            node.stop("interrupted")
            until = time.monotonic() + 0.3
            while rclpy.ok() and time.monotonic() < until:
                rclpy.spin_once(node, timeout_sec=0.05)
        return 130
    finally:
        if node is not None:
            if rclpy.ok() and node.stop_at is None:
                node.publish()
            node.destroy_node()
        if playback is not None:
            playback.close()
        rclpy.try_shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", help="path to robot_world.csv")
    parser.add_argument("--check-plan", action="store_true", help="validate CSV without ROS 2")
    parser.add_argument("--enable-motion", action="store_true", help="publish velocity commands")
    parser.add_argument("--sync-from", help="video PC IPv4 address or hostname; use the video clock")
    parser.add_argument("--sync-port", type=port_number, default=5006, help="local UDP playback port")
    parser.add_argument("--sync-log", help="CSV file for playback and control decisions")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing sync CSV")
    parser.add_argument("--sync-timeout", type=positive, default=0.30, help="playback packet timeout in seconds")
    parser.add_argument("--odom-topic", default="/odom")
    parser.add_argument("--cmd-topic", default="/cmd_vel")
    parser.add_argument("--rate", type=positive, default=25.0, help="control rate in Hz")
    parser.add_argument("--odom-timeout", type=positive, default=0.25, help="maximum odometry age in seconds")
    parser.add_argument("--max-error", type=positive, default=0.35, help="position abort threshold in meters")
    parser.add_argument("--max-yaw-error", type=positive, default=0.8, help="heading abort threshold in radians")
    parser.add_argument("--max-v", type=positive, default=0.60, help="speed limit in m/s")
    parser.add_argument("--max-w", type=positive, default=1.80, help="turn rate limit in rad/s")
    parser.add_argument("--max-accel", type=positive, default=1.0, help="linear acceleration limit in m/s²")
    parser.add_argument("--max-yaw-accel", type=positive, default=4.0, help="angular acceleration limit in rad/s²")
    args = parser.parse_args()
    if args.overwrite and not args.sync_log:
        parser.error("--overwrite requires --sync-log")
    if args.sync_log and not args.sync_from:
        parser.error("--sync-log requires --sync-from")
    try:
        plan = Plan(args.plan)
        if args.check_plan:
            first = plan.rows[0]
            print(f"{len(plan.rows)} samples, {plan.duration:.3f} s, "
                  f"start x={first.x:.3f} m, y={first.y:.3f} m, yaw={first.yaw:.3f} rad")
            return 0
        if args.overwrite:
            log_path = Path(args.sync_log)
            if log_path.exists() and log_path.samefile(args.plan):
                raise ValueError("The sync log must be a different file from the trajectory CSV.")
        with sync_log(args.sync_log, CONTROL_LOG_COLUMNS, overwrite=args.overwrite) as log:
            return run_ros(args, plan, log)
    except ImportError as exc:
        print(f"Source the ROS 2 environment before running the follower: {exc}", file=sys.stderr)
        return 1
    except (ValueError, OSError, csv.Error) as exc:
        print(exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
