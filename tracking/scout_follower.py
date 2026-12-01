"""
Trajectory follower for the Scout Mini (numpy only, no ROS).

Used twice, so that what is tested is exactly what drives the robot:
  - scout_player.py runs it on the robot (pose from /odom, commands to /cmd_vel)
  - floor_robot.execution_check runs it against a simulated, imperfect Scout Mini

The follower replays a robot_<mode>.csv (time_s, x_m, y_m, heading_rad, v_ms, w_rads) as feed-forward and adds
small corrections from the measured pose:
  - behind / ahead of the planned point: drive a bit faster / slower
  - off to the side or pointing the wrong way: steer a bit (only while moving, never on the spot)
  - `lead` seconds of look-ahead on the feed-forward compensate the delay between a command and the wheels
    reacting (latency + motor response); the pose error is measured against the plan at the current time
  - no creeping: position errors below `deadband` are ignored, and a correction while the plan stands still is
    either at least `v_min` (the motors really move) or nothing
  - speed, turn rate, acceleration and angular acceleration stay within the limits
"""
import csv
import math

import numpy as np


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def soft_deadband(e, band):
    return math.copysign(max(0.0, abs(e) - band), e)


class Trajectory:
    """Time-indexed robot trajectory; before its start and after its end the robot stands still."""

    def __init__(self, t, x, y, th, v, w):
        self.t = np.asarray(t, float)
        self.x = np.asarray(x, float)
        self.y = np.asarray(y, float)
        self.th = np.unwrap(np.asarray(th, float))
        self.v = np.asarray(v, float)
        self.w = np.asarray(w, float)

    @classmethod
    def load(cls, path, start=None, end=None):
        with open(path) as f:
            rows = [[float(v) for v in r] for r in list(csv.reader(f))[1:]]
        a = np.array(rows)
        keep = np.ones(len(a), dtype=bool)
        if start is not None:
            keep &= a[:, 0] >= start
        if end is not None:
            keep &= a[:, 0] <= end
        a = a[keep]
        if len(a) < 2:
            raise ValueError(f"no trajectory rows in {path} for the selected time range")
        return cls(*a.T[:6])

    @property
    def start_pose(self):
        return self.x[0], self.y[0], self.th[0]

    def at(self, t):
        """(x, y, heading, v, w) at time t."""
        if t <= self.t[0] or t >= self.t[-1]:
            k = 0 if t <= self.t[0] else -1
            return self.x[k], self.y[k], self.th[k], 0.0, 0.0
        i = int(np.searchsorted(self.t, t)) - 1
        f = (t - self.t[i]) / (self.t[i + 1] - self.t[i])

        def lerp(a):
            return a[i] + f * (a[i + 1] - a[i])
        return lerp(self.x), lerp(self.y), lerp(self.th), lerp(self.v), lerp(self.w)


class Follower:
    def __init__(self, traj, v_max=1.0, w_max=2.0, a_max=1.0, alpha_max=4.0, lead=0.12, k_fwd=1.5, k_lat=4.0,
                 k_th=3.0, deadband=0.015, v_min=0.03, turn_speed=0.1, closed_loop=True):
        self.traj = traj
        self.v_max, self.w_max, self.a_max, self.alpha_max = v_max, w_max, a_max, alpha_max
        self.lead = lead
        self.k_fwd, self.k_lat, self.k_th = k_fwd, k_lat, k_th
        self.deadband, self.v_min, self.turn_speed = deadband, v_min, turn_speed
        self.closed_loop = closed_loop
        self.v = self.w = 0.0

    def command(self, t, pose, dt):
        """Velocity command (v m/s, w rad/s) at video time t, given the measured pose (x, y, heading)."""
        # Feed-forward from `lead` seconds ahead (the wheels react that much later); the measured pose is compared
        # with where the robot should be now
        _, _, _, v_r, w_r = self.traj.at(t + self.lead)
        v, w = v_r, w_r
        if self.closed_loop and pose is not None:
            x_r, y_r, th_r, _, _ = self.traj.at(t)
            x, y, th = pose
            ex, ey = x_r - x, y_r - y
            e_fwd = soft_deadband(math.cos(th) * ex + math.sin(th) * ey, self.deadband)
            e_left = soft_deadband(-math.sin(th) * ex + math.cos(th) * ey, self.deadband)
            e_th = wrap(th_r - th)
            moving = min(1.0, abs(v_r) / self.turn_speed)
            v = v_r * math.cos(e_th) + self.k_fwd * e_fwd
            w = w_r + self.k_lat * v_r * e_left + self.k_th * moving * math.sin(e_th)
            if abs(v_r) < 1e-3 and abs(v) < self.v_min:
                # The plan stands still: either a real correction move or none at all (no creeping)
                v = math.copysign(self.v_min, v) if abs(e_fwd) > 2 * self.deadband else 0.0
        v = min(max(v, -self.v_max), self.v_max)
        w = min(max(w, -self.w_max), self.w_max)
        self.v += min(max(v - self.v, -self.a_max * dt), self.a_max * dt)
        self.w += min(max(w - self.w, -self.alpha_max * dt), self.alpha_max * dt)
        return self.v, self.w
