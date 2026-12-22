"""Follow a timed SCOUT MINI trajectory using ROS 2 odometry."""

import argparse
from bisect import bisect_right
from collections import deque
import csv
from dataclasses import dataclass, replace
import math
from pathlib import Path
import sys
import time

from playback_sync import PlaybackReceiver, port_number, sync_log
from vision_init import VisionReceiver, initial_command, within_stage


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


def interpolate_odom(history, timestamp):
    """Interpolate a local monotonic timestamp within recent odometry."""
    if not history or timestamp < history[0][0]:
        return None
    if timestamp >= history[-1][0]:
        return history[-1][1]
    samples = list(history)
    for (t0, first), (t1, second) in zip(samples, samples[1:]):
        if t0 <= timestamp <= t1:
            fraction = (timestamp - t0) / (t1 - t0)
            return (first[0] + fraction * (second[0] - first[0]),
                    first[1] + fraction * (second[1] - first[1]),
                    wrap(first[2] + fraction * wrap(second[2] - first[2])))
    return None


def correct_pose(predicted, measured, gain, position_gate, yaw_gate):
    """Bound each visual correction and reject inconsistent observations."""
    dx, dy = measured[0] - predicted[0], measured[1] - predicted[1]
    distance = math.hypot(dx, dy)
    yaw_error = wrap(measured[2] - predicted[2])
    if distance > position_gate or abs(yaw_error) > yaw_gate:
        return None, distance, yaw_error
    fraction = min(gain, 0.03 / distance) if distance else gain
    corrected = (predicted[0] + fraction * dx, predicted[1] + fraction * dy,
                 wrap(predicted[2] + limit(gain * yaw_error, 0.04)))
    return corrected, distance, yaw_error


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
    "vision_status", "vision_session", "vision_seq", "vision_x_m", "vision_y_m", "vision_yaw_rad",
    "vision_position_innovation_m", "vision_yaw_innovation_rad",
    "uncorrected_x_m", "uncorrected_y_m", "uncorrected_yaw_rad",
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
    vision = None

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
            self.stage_anchor = plan.rows[0]
            self.vision_odom_anchor = None
            self.initial_odom_anchor = None
            self.initial_stage_anchor = None
            self.odom_history = deque()
            self.last_vision_packet = None
            self.vision_status = "disabled" if vision is None else "initializing"
            self.vision_innovation = (None, None)
            self.initializing = False
            self.settle_start = None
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
            if (self.odom_start is not None or self.initializing) and frames != self.frames:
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
            if log is not None or vision is not None:
                twist = msg.twist.twist
                self.odom_velocity = (twist.linear.x, twist.angular.z)
            self.frames = frames
            self.stamp_ns = stamp_ns
            self.last_odom = time.monotonic()
            if vision is not None:
                self.odom_history.append((self.last_odom, self.pose))
                while len(self.odom_history) > 1 and self.odom_history[1][0] < self.last_odom - args.vision_latency - 1:
                    self.odom_history.popleft()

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
                pose = self.estimated_pose()
            elif vision is not None and self.initializing:
                initial = plan.rows[0]
                target = (initial.x, initial.y, initial.yaw)
                pose = (None, None, None)
            else:
                target = pose = (None, None, None)
            camera = (vision.session, vision.seq, *(vision.pose or (None, None, None))) if vision else (None,) * 5
            uncorrected = (stage_pose(self.pose, self.initial_odom_anchor, self.initial_stage_anchor)
                           if self.initial_odom_anchor is not None else (None, None, None))
            log.writerow((*sample, event, int(self.publisher is not None), v, w,
                          *target, *pose, *self.odom_velocity, self.stamp_ns,
                          self.vision_status, *camera, *self.vision_innovation, *uncorrected))

        def stop(self, reason, failed=False):
            if self.stop_at is None:
                self.stop_at = time.monotonic()
                self.failed = failed
                report = self.get_logger().error if failed else self.get_logger().info
                report(reason)
                self.command(0.0, 0.0, reason)
            else:
                self.publish()

        def estimated_pose(self):
            anchor = self.vision_odom_anchor if self.vision_odom_anchor is not None else self.odom_start
            return stage_pose(self.pose, anchor, self.stage_anchor)

        def update_vision(self, now):
            # Never apply a correction twice for a repeated control tick.
            if vision.session_changed:
                self.vision_status = "session_changed"
                self.stop("camera session changed; recalibration required", failed=True)
                return
            if vision.received_at is None or now - vision.received_at > args.vision_timeout or vision.pose is None:
                self.vision_status = "odometry_only"
                self.vision_innovation = (None, None)
                return
            key = (vision.session, vision.seq)
            if key == self.last_vision_packet:
                return
            self.last_vision_packet = key
            self.vision_innovation = (None, None)
            if not within_stage(vision.pose, args.stage_width, args.stage_depth, 0):
                self.vision_status = "rejected_outside_stage"
                return
            sample = interpolate_odom(self.odom_history, vision.received_at - args.vision_latency)
            if sample is None:
                self.vision_status = "missing_odom_history"
                return
            predicted = stage_pose(sample, self.vision_odom_anchor, self.stage_anchor)
            corrected, distance, yaw_error = correct_pose(
                predicted, vision.pose, args.vision_gain, args.vision_position_gate, args.vision_yaw_gate)
            self.vision_innovation = (distance, yaw_error)
            if corrected is None:
                self.vision_status = "rejected_innovation"
                return
            # Re-anchor at the odometry sample corresponding to the observation.
            # Subsequent odometry motion is transformed by the corrected alignment.
            self.vision_odom_anchor = sample
            self.stage_anchor = replace(self.stage_anchor, x=corrected[0], y=corrected[1], yaw=corrected[2])
            self.vision_status = "fused"

        def initialize_from_vision(self, now):
            if (
                vision.received_at is None
                or now - vision.received_at > args.vision_timeout
                or vision.pose is None
            ):
                # Reset settling timer
                self.settle_start = None

                # Stop motion without terminating the program
                self.v = self.w = 0.0
                self.vision_status = "waiting_for_aruco"
                self.command(0.0, 0.0, "waiting_for_aruco")

                # Limit warning messages to once per second
                if now - self.last_log >= 1.0:
                    self.last_log = now
                    self.get_logger().warning(
                        "ArUco pose unavailable; waiting for recovery"
                    )

                return False
            if vision.session_changed and self.initializing:
                self.stop("camera tracking restarted during initialization", failed=True)
                return False
            if not within_stage(vision.pose, args.stage_width, args.stage_depth, args.stage_margin):
                self.stop("robot center outside initialization boundary", failed=True)
                return False
            vision.session_changed = False
            self.initializing = True
            v, w, arrived = initial_command(vision.pose, plan.rows[0], args.init_position_tolerance,
                                            args.init_yaw_tolerance)
            self.command(limit(v, args.max_v), limit(w, args.max_w), "initializing")
            stationary = (abs(self.odom_velocity[0]) < 0.02 and abs(self.odom_velocity[1]) < 0.05)
            if not arrived or not stationary:
                self.settle_start = None
                return False
            if self.settle_start is None:
                self.settle_start = now
                return False
            if now - self.settle_start < 0.4:
                return False
            x, y, yaw = vision.pose
            self.stage_anchor = replace(plan.rows[0], x=x, y=y, yaw=yaw)
            self.initializing = False
            self.get_logger().info(f"ArUco initial pose aligned: x={x:.3f}, y={y:.3f}, yaw={yaw:.3f}")
            return True

        def step(self):
            now = time.monotonic()
            if self.stop_at is not None:
                self.publish()
                return
            fresh = (self.last_odom is not None and now - self.last_odom <= args.odom_timeout
                     and -0.05 <= (self.get_clock().now().nanoseconds - self.stamp_ns) / 1e9
                     <= args.odom_timeout)
            if vision is not None:
                vision.poll()
            packet = None
            if playback is not None:
                if playback.received_at is not None and now - playback.received_at > args.sync_timeout:
                    if self.odom_start is not None or self.initializing:
                        self.stop("playback stream expired; trajectory aborted", failed=True)
                        return
                playback.poll(now, self.odom_start is not None or self.initializing, args.sync_timeout)
                if playback.fault:
                    self.stop(playback.fault, failed=True)
                    return
                packet = playback.latest
                if packet is None or now - playback.received_at > args.sync_timeout:
                    if self.initializing:
                        self.stop("playback stream unavailable during initialization", failed=True)
                    return
                if packet.state == "invalid":
                    self.stop("restart the playback sender after a seek or speed change", failed=True)
                    return

            if self.odom_start is None:
                if not fresh or (self.publisher is not None and self.publisher.get_subscription_count() == 0):
                    if self.initializing:
                        self.stop("odometry or velocity subscriber unavailable during initialization", failed=True)
                    return
                if packet is not None and (packet.state != "paused" or packet.position > 0.10):
                    if self.initializing:
                        self.stop("video started before ArUco initialization completed", failed=True)
                    return
                if vision is not None and not self.initialize_from_vision(now):
                    return
                self.odom_start = self.pose
                self.initial_odom_anchor = self.pose
                self.initial_stage_anchor = self.stage_anchor
                if vision is not None:
                    self.vision_odom_anchor = self.pose
                    self.last_vision_packet = (vision.session, vision.seq)
                    self.vision_status = "fused"
                if playback is not None:
                    self.get_logger().info("Playback synchronized at start; ready to play")
                self.started_at = self.last_step = now
            if not fresh:
                self.stop("odometry expired; trajectory aborted", failed=True)
                return
            if self.publisher is not None and self.publisher.get_subscription_count() == 0:
                self.stop("velocity subscriber disconnected; trajectory aborted", failed=True)
                return
            if vision is not None:
                self.update_vision(now)
                if self.stop_at is not None:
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
            pose = self.estimated_pose()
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
                                       f"command={self.v:.3f} m/s, {self.w:.3f} rad/s vision={self.vision_status}")

    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = None
    try:
        if args.sync_from:
            playback = PlaybackReceiver(args.sync_from, args.sync_port)
        if args.vision_from:
            vision = VisionReceiver(args.vision_from, args.vision_port, args.vision_marker_id)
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
        if vision is not None:
            vision.close()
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
    parser.add_argument("--vision-from", help="camera PC IPv4 address; initialize and continuously correct stage pose")
    parser.add_argument("--vision-port", type=port_number, default=5005)
    parser.add_argument("--vision-marker-id", type=int, choices=range(50), default=0)
    parser.add_argument("--vision-timeout", type=positive, default=0.30)
    parser.add_argument("--vision-gain", type=positive, default=0.2, help="fraction of each accepted visual innovation")
    parser.add_argument("--vision-position-gate", type=positive, default=0.35, help="maximum visual position innovation (m)")
    parser.add_argument("--vision-yaw-gate", type=positive, default=0.6, help="maximum visual heading innovation (rad)")
    parser.add_argument("--vision-latency", type=float, default=0.0, help="estimated camera-to-receiver latency (s)")
    parser.add_argument("--stage-width", type=positive, default=3.0)
    parser.add_argument("--stage-depth", type=positive, default=2.0)
    parser.add_argument("--stage-margin", type=positive, default=0.45, help="minimum robot center distance from edge (m)")
    parser.add_argument("--init-position-tolerance", type=positive, default=0.03)
    parser.add_argument("--init-yaw-tolerance", type=positive, default=0.06)
    parser.add_argument("--odom-topic", default="/odom")
    parser.add_argument("--cmd-topic", default="/cmd_vel")
    parser.add_argument("--rate", type=positive, default=25.0, help="control rate in Hz")
    parser.add_argument("--odom-timeout", type=positive, default=0.25, help="maximum odometry age in seconds")
    parser.add_argument("--max-error", type=positive, default=0.35, help="position abort threshold in meters")
    parser.add_argument("--max-yaw-error", type=positive, default=0.8, help="heading abort threshold in radians")
    parser.add_argument("--max-v", type=positive, default=1.0, help="speed limit in m/s")
    parser.add_argument("--max-w", type=positive, default=2.1, help="turn rate limit in rad/s")
    parser.add_argument("--max-accel", type=positive, default=1.6, help="linear acceleration limit in m/s²")
    parser.add_argument("--max-yaw-accel", type=positive, default=7.2, help="angular acceleration limit in rad/s²")
    args = parser.parse_args()
    if args.vision_gain > 1:
        parser.error("--vision-gain must be at most 1")
    if not 0 <= args.vision_latency < math.inf:
        parser.error("--vision-latency must be finite and nonnegative")
    if args.overwrite and not args.sync_log:
        parser.error("--overwrite requires --sync-log")
    if args.sync_log and not args.sync_from:
        parser.error("--sync-log requires --sync-from")
    try:
        plan = Plan(args.plan)
        if args.vision_from:
            target = plan.rows[0]
            if not within_stage((target.x, target.y, target.yaw), args.stage_width, args.stage_depth, args.stage_margin):
                raise ValueError("initial plan pose is outside the configured stage boundary")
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
