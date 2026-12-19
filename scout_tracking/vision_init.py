"""Receive absolute stage poses and guide the robot to its initial pose."""

import json
import math
import socket
import time


class VisionReceiver:
    def __init__(self, host, port, marker_id):
        self.host = socket.gethostbyname(host)
        self.marker_id = marker_id
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.socket.bind(("0.0.0.0", port))
            self.socket.setblocking(False)
        except OSError:
            self.socket.close()
            raise
        self.session = None
        self.seq = -1
        self.pose = None
        self.received_at = None
        self.session_changed = False

    def poll(self):
        for _ in range(64):
            try:
                payload, peer = self.socket.recvfrom(2048)
            except BlockingIOError:
                return
            if peer[0] != self.host:
                continue
            try:
                data = json.loads(payload)
                if (not isinstance(data, dict) or data.get("version") != 1
                        or data.get("frame_id") != "map" or data.get("marker_id") != self.marker_id):
                    continue
                session, seq = data["session_id"], data["seq"]
                if not isinstance(session, str) or type(seq) is not int or seq < 0:
                    continue
                if session == self.session and seq <= self.seq:
                    continue
                pose = data["pose"]
                if pose is not None:
                    pose = tuple(float(pose[key]) for key in ("x_m", "y_m", "yaw_rad"))
                    if not all(map(math.isfinite, pose)) or abs(pose[2]) > math.pi:
                        continue
            except (KeyError, TypeError, ValueError, OverflowError, RecursionError):
                continue
            if self.session is not None and session != self.session:
                self.session_changed = True
            self.session, self.seq, self.pose = session, seq, pose
            self.received_at = time.monotonic()

    def close(self):
        self.socket.close()


def within_stage(pose, width, depth, margin):
    x, y, _ = pose
    return margin <= x <= width - margin and margin <= y <= depth - margin


def initial_command(pose, target, position_tolerance, yaw_tolerance):
    """Rotate toward the target, drive slowly, then align with the target yaw."""
    x, y, yaw = pose
    dx, dy = target.x - x, target.y - y
    distance = math.hypot(dx, dy)
    yaw_error = math.remainder(target.yaw - yaw, math.tau)
    if distance <= position_tolerance:
        if abs(yaw_error) <= yaw_tolerance:
            return 0.0, 0.0, True
        return 0.0, max(-0.6, min(0.6, 2.0 * yaw_error)), False
    bearing_error = math.remainder(math.atan2(dy, dx) - yaw, math.tau)
    w = max(-0.6, min(0.6, 2.0 * bearing_error))
    v = min(0.2, distance) * max(0.0, math.cos(bearing_error)) if abs(bearing_error) < 0.25 else 0.0
    return v, w, False
