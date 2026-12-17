"""
Task 2: planning, robot trajectory and execution check for floor_path_center.py and floor_path_planned.py, made to
run on a real Scout Mini. Measurement, movement blocks and the matching scores come from floor_common.py.
  Planning     movement blocks separated by gaps, cuts and standing phases; within a block the robot copies Jerry's
               calmed velocity without lag; the variants differ only in where each block starts (start_rule).
               No crawling: inside a block, robot speeds below --min-speed become 0 (real motors stall or stutter
               at a few cm/s); the velocity is smoothed (--smooth) so the commands are jerk-limited. Depth changes are
               straight diagonals, one per sideways run (--min-run, --min-depth, at most --depth-angle), instead of
               depth wiggles that need constant turning. Repositioning moves are decisive (--reposition-speed /
               --standing-speed peak speed, then the robot waits), moves under 5 cm are skipped, the plan keeps
               --drift-margin from the stage edge, and at the end of the clip the robot returns to the centre if
               there is time.
  Robot        the trajectory is generated directly for a skid-steer robot that always faces the stage's +X direction
               (parallel to the screen) within --depth-angle + --heading-margin: it drives forwards / backwards for
               Jerry's left / right motion and steers only slightly for depth, so it never turns around or spins on
               the spot (only gentle re-alignment at standstill). Speed, acceleration, jerk, turn rate and angular
               acceleration are limited, the reference is interpolated smoothly between video frames, and the robot
               brakes to a standstill after the last frame.
  Check        execution_check runs the trajectory with the same follower as the robot (scout_follower.py) against a
               simulated imperfect Scout Mini: command latency, motor lag, a deadzone at crawling speeds, wheel slip
               while turning (which odometry does not see) and a speed calibration error, in --exec-runs random runs.
               It reports how far the real robot would end up from the plan and whether its body stays on the stage.
"""
import math
from collections import deque
from pathlib import Path

import numpy as np

import floor_common as fc
from scout_follower import Follower, Trajectory, soft_deadband


def add_arg(p, name, **kw):
    """add_argument unless an option with this name exists (variants that share options can be combined)."""
    if name not in p._option_string_actions:
        p.add_argument(name, **kw)


def add_robot_args(p):
    add_arg(p, "--min-speed", type=float, default=0.04,
            help="robot speeds below this (m/s) inside a movement become 0: motors stall or jerk at crawling speed")
    add_arg(p, "--smooth", type=float, default=0.15,
            help="zero-phase smoothing of the robot's velocity in seconds (limits jerk)")
    add_arg(p, "--depth-angle", type=float, default=20.0,
            help="largest heading (degrees off the left/right axis) for depth changes and repositioning moves; "
                 "less turning = less wheel-slip drift on the real robot")
    add_arg(p, "--min-run", type=float, default=1.0,
            help="shortest sideways run (seconds) that may carry a depth change (as one straight diagonal)")
    add_arg(p, "--min-depth", type=float, default=0.1,
            help="smallest depth change (metres) worth turning for; smaller ones are ignored")
    add_arg(p, "--reposition-speed",type=float, default=0.4,
            help="peak speed (m/s) of repositioning moves while Jerry is out of view")
    add_arg(p, "--standing-speed", type=float, default=0.2,
            help="peak speed (m/s) of repositioning moves while Jerry stands still")
    add_arg(p, "--settle", type=float, default=0.3,
            help="seconds the robot waits after a movement block before it starts repositioning")
    add_arg(p, "--no-home", dest="home", action="store_false",
            help="do not return to the stage centre after Jerry's last movement")
    add_arg(p, "--heading-margin", type=float, default=10.0,
            help="extra heading (degrees) beyond --depth-angle the robot may use to correct its depth")
    add_arg(p, "--jerk-max", type=float, default=5.0, help="robot jerk limit in m/s^3")
    add_arg(p, "--align-rate", type=float, default=0.25,
            help="turn rate (rad/s) for re-aligning parallel to the screen while (almost) standing still")
    add_arg(p, "--lead", type=float, default=0.25,
            help="look-ahead of the simulated follower in seconds (compensates the robot's command latency)")
    add_arg(p, "--exec-runs", type=int, default=20,
            help="random runs of the execution check on an imperfect simulated Scout Mini (0 = skip)")
    add_arg(p, "--drift-margin", type=float, default=0.15,
            help="extra distance (m) the plan keeps from the stage edge, for odometry drift on the real robot")
    add_arg(p, "--exec-heading", default="odom", choices=["odom", "gyro"],
            help="heading source of the simulated robot in the execution check: wheel odometry only (default, "
                 "worst case) or a gyro on the robot")


# ---------- Planning ----------

def robot_velocity(v, v_lim, max_step, min_speed, smooth_frames, crawl=0.03):
    """
    Robot velocity for one block: limited, no crawling speeds, acceleration limited and smoothed (no lag).
    Smoothing turns short bumps into long low-speed tails; tails below `crawl` m/s that last two frames or more
    are removed as well (they move the robot by at most a centimetre or two).
    """
    v = np.clip(v, -v_lim, v_lim)
    v[np.abs(v) < min_speed] = 0.0
    v = fc.gaussian_smooth(fc.zero_lag_rate_limit(v, max_step), smooth_frames)
    if min_speed > 0:
        for run in fc.runs(list(np.flatnonzero((np.abs(v) > 0) & (np.abs(v) < crawl)))):
            if len(run) >= 2:
                v[run] = 0.0
    return v


def depth_as_diagonals(VX, VZ, dt, tan_max, min_run_s, min_depth):
    """
    Depth velocity for one block as straight diagonals: in every sideways run (constant direction, at least
    `min_run_s` long) the robot drives one straight line, tilted so that it covers Jerry's depth change over the run
    (at most `tan_max` of the sideways distance). Each depth change costs one gentle turn in and one turn out, small
    changes (below `min_depth` metres) and short runs cost none. A skid-steer robot that faces the left/right axis
    cannot follow depth wiggles without turning back and forth, and every turn adds drift on the real robot.
    """
    VY = np.zeros_like(VX)
    moving = np.sign(np.where(np.abs(VX) > 1e-3, VX, 0.0))
    k = 0
    while k < len(VX):
        if moving[k] == 0:
            k += 1
            continue
        e = k
        while e + 1 < len(VX) and moving[e + 1] == moving[k]:
            e += 1
        dx = VX[k:e + 1].sum() * dt
        dz = VZ[k:e + 1].sum() * dt
        if (e - k + 1) * dt >= min_run_s and abs(dz) >= min_depth:
            VY[k:e + 1] = np.clip(dz / dx, -tan_max, tan_max) * VX[k:e + 1]
        k = e + 1
    return VY


def slope_limit(prev, target, tan_max):
    """Move the target's depth towards prev so that the straight move needs at most the --depth-angle heading."""
    d = target - prev
    max_dy = tan_max * abs(d[0])
    if abs(d[1]) > max_dy:
        target = np.array([target[0], prev[1] + math.copysign(max_dy, d[1])])
    return target


def move_duration(dist, v_peak, args):
    """Duration of a decisive minimum-jerk move: peak speed v_peak, within --reposition of the acceleration limit."""
    if dist < 1e-3:
        return 0.0
    return max(1.875 * dist / max(v_peak, 1e-3), math.sqrt(5.774 * dist / (args.reposition * args.a_max)), 0.6)


def plan_scenes(feat, meas, win, args, strategy, start_rule):
    """
    Reference path on the stage for the center and planned variants (see the module docstring):
      - blocks: a new block starts after a gap (Jerry not visible for at least --min-gap seconds), at every cut,
        and after a standing phase of at least --min-standing seconds
      - ramps: if Jerry is already moving at a block's edge, the block borrows a ramp margin (at most a third of
        the gap next to it) so the robot can already be moving when he runs into view and brake after he leaves
      - strategy "planned": a block that needs more room than the stage has is scaled down and positions are
        clipped to the workspace; "centre": blocks are not scaled and the whole path is squeezed into the
        workspace with a soft limit around the centre (the robot slows down near a wall instead of stopping dead)
    `start_rule(kind, prev, box_lo, box_hi, j0, avail, ctx)` returns (target, peak_speed) for the move before a
    block, where avail is the time the move may take; the target is then slope-limited and the move is timed here.
    If args has a `velocity_hook(a0, a1, VX, k)` (Task 3 events, robot_events.py), it may reshape each block's
    sideways velocity (window frames a0..a1, m/s) before the path is built from it.
    Returns (X, Y, k, counts).
    """
    velocity_hook = getattr(args, "velocity_hook", None)
    s = fc.smooth_measurements(feat, meas, args)
    fps = float(feat["meta"]["fps"])
    dt = 1.0 / fps
    t_win = feat["time_s"][win]
    vx = s["vx"][win]
    vz = s["vz"][win]
    active = np.isfinite(vx)
    k = fc.speed_scale(np.nan_to_num(vx), np.zeros(len(win)), args.v_max, fill=args.fill, k_max=args.k_max)
    lo, hi = fc.workspace(args)
    lo, hi = lo + args.drift_margin, hi - args.drift_margin  # room for odometry drift on the real robot
    room = hi - lo
    centre = fc.stage_centre(args)
    tan_max = np.tan(np.radians(args.depth_angle))
    v_lim = 0.9 * args.v_max
    max_step = 0.8 * args.a_max * dt
    ramp = int(np.ceil(v_lim / (0.8 * args.a_max) * fps))
    X, Y = np.full(len(win), np.nan), np.full(len(win), np.nan)
    blocks = fc.plan_blocks(active, meas["still"][win], feat["shot"][win], int(round(args.min_gap * fps)),
                            int(round(args.min_standing * fps)))
    counts = {"gap": [0, 0], "still": [0, 0], "cut": [0, 0], "scaled": 0, "blocks": len(blocks)}
    ctx = {"lo": lo, "hi": hi, "room": room, "centre": centre, "feat": feat, "win": win}
    prev = centre.copy()
    prev_j, prev_t = -1, t_win[0]

    def move(j_end, target, v_peak, t_free):
        """Fill frames prev_j+1 .. j_end-1 with a decisive move from prev to target that starts after --settle."""
        settle = args.settle if prev_j >= 0 else 0.0
        duration = min(move_duration(np.hypot(*(target - prev)), v_peak, args), max(t_free - settle, 1e-6))
        for j in range(prev_j + 1, j_end):
            f = fc.min_jerk((t_win[j] - prev_t - settle) / max(duration, 1e-9))
            X[j], Y[j] = prev + (target - prev) * f

    for n_b, (j0, j1, kind) in enumerate(blocks):
        free_before = j0 - prev_j - 1
        free_after = (blocks[n_b + 1][0] if n_b + 1 < len(blocks) else len(win)) - j1 - 1
        pad0 = min(ramp, free_before // 3) if abs(k * np.nan_to_num(vx[j0])) > 0.05 else 0
        pad1 = min(ramp, free_after // 3) if abs(k * np.nan_to_num(vx[j1])) > 0.05 else 0
        a0, a1 = j0 - pad0, j1 + pad1
        VX = robot_velocity(k * np.nan_to_num(vx[a0:a1 + 1]), v_lim, max_step, args.min_speed, args.smooth * fps)
        if velocity_hook is not None:
            VX = velocity_hook(a0, a1, VX, k)
        VY =depth_as_diagonals(VX, k * np.nan_to_num(vz[a0:a1 + 1]), dt, tan_max, args.min_run, args.min_depth)
        path = np.column_stack([np.concatenate([[0.0], np.cumsum(VX[:-1]) * dt]),
                                np.concatenate([[0.0], np.cumsum(VY[:-1]) * dt])])
        if strategy == "planned":
            scale = min(1.0, *(room / np.maximum(np.ptp(path, axis=0), 1e-9)))
            if scale < 1.0:
                counts["scaled"] += 1
                path *= scale
        box_lo = lo - path.min(axis=0)
        box_hi = hi - path.max(axis=0)
        window = t_win[a0] - prev_t
        avail = window - args.align - (args.settle if prev_j >= 0 else 0.0)
        counts[kind][0] += 1
        target, v_peak = start_rule(kind, prev, box_lo, box_hi, j0, avail, ctx) if avail > 0 else (prev, 0.0)
        target = slope_limit(prev, target, tan_max)
        if np.hypot(*(target - prev)) < 0.05:
            target = prev  # not worth a move: tiny moves are slow crawls on a real robot
        else:
            counts[kind][1] += 1
        move(a0, target, v_peak, window - args.align)
        block_xy = target + path
        if strategy == "planned":
            block_xy = np.clip(block_xy, lo, hi)
        X[a0:a1 + 1], Y[a0:a1 + 1] = block_xy[:, 0], block_xy[:, 1]
        prev = block_xy[-1]
        prev_j, prev_t = a1, t_win[a1]
    # After Jerry's last movement: back to the centre (if there is time), so the next run starts from there too
    target = prev
    avail = t_win[-1] - prev_t - args.settle
    if args.home and avail > 0:
        target = fc.choose_start(prev, lo, hi, centre, fc.reach(avail, args.reposition, args))
        target = slope_limit(prev, target, tan_max)
    move(len(win), target, args.reposition_speed, t_win[-1] - prev_t)
    if strategy == "centre":
        half = room / 2
        X = centre[0] + fc.soft_limit(X - centre[0], half[0])
        Y = centre[1] + fc.soft_limit(Y - centre[1], half[1])
    return X, Y, k, counts


# ---------- Robot trajectory ----------

def generate_trajectory(t_ref, X_ref, Y_ref, args, dt=0.02, kp=2.0, k_th=4.0, deadband=0.01, turn_speed=0.15,
                        ref_smooth=0.08, tail=3.0, limits=None):
    """
    Trajectory of a skid-steer robot that follows the reference (feed-forward + position feedback) and always faces
    the stage's +X direction within --depth-angle + --heading-margin. Returns a dict of arrays (t, x, y, theta, v,
    w, ref_x, ref_y) at `dt` steps; it runs on past the last frame until the robot stands still (at most `tail`
    seconds). `limits(t)` may return per-step (acceleration, jerk) limits instead of --a-max / --jerk-max (short
    gestures of Task 3 use more).
    """
    t = np.arange(t_ref[0], t_ref[-1] + tail + 1e-9, dt)
    a_lim, j_lim = limits(t) if limits is not None else (np.full(len(t), args.a_max), np.full(len(t), args.jerk_max))
    rx = fc.gaussian_smooth(np.interp(t, t_ref, X_ref), ref_smooth / dt)
    ry = fc.gaussian_smooth(np.interp(t, t_ref, Y_ref), ref_smooth / dt)
    vx_ff = np.gradient(rx, dt)
    vy_ff = np.gradient(ry, dt)
    th_env = np.radians(args.depth_angle + args.heading_margin)
    n = len(t)
    px, py, th = np.empty(n), np.empty(n), np.empty(n)
    v_out, w_out = np.zeros(n), np.zeros(n)
    px[0], py[0], th[0] = rx[0], ry[0], 0.0
    v = a = w = 0.0
    end = n
    for k in range(1, n):
        ex = soft_deadband(rx[k - 1] - px[k - 1], deadband)
        ey = soft_deadband(ry[k - 1] - py[k - 1], deadband)
        dx = vx_ff[k - 1] + kp * ex
        dy = vy_ff[k - 1] + kp * ey
        # Heading for the wanted direction of travel, always close to the +X axis (backwards = negative speed);
        # steer back towards the axis when (almost) not moving sideways
        moving = min(1.0, abs(dx) / turn_speed)
        th_des = np.clip(math.atan(dy / dx), -th_env, th_env) * moving if abs(dx) > 1e-9 else 0.0
        w_cmd = np.clip(k_th * (th_des - th[k - 1]), -args.w_max, args.w_max)
        if abs(v) < 0.05:
            w_cmd = np.clip(w_cmd, -args.align_rate, args.align_rate)
        w += np.clip(w_cmd - w, -args.alpha_max * dt, args.alpha_max * dt)
        v_des = np.clip(dx * math.cos(th[k - 1]) + dy * math.sin(th[k - 1]), -args.v_max, args.v_max)
        if abs(v_des) < args.min_speed and abs(vx_ff[k - 1]) < 1e-3 and abs(vy_ff[k - 1]) < 1e-3:
            v_des = 0.0  # the plan stands still: no crawling corrections
        a_des = np.clip((v_des - v) / dt, -a_lim[k], a_lim[k])
        a += np.clip(a_des - a, -j_lim[k] * dt, j_lim[k] * dt)
        v_new = v + a * dt
        if (v_new - v_des) * (v - v_des) < 0:  # do not overshoot the wanted speed
            v_new, a = v_des, 0.0
        if abs(v_new) > args.v_max:  # never above the speed limit
            v_new, a = float(np.clip(v_new, -args.v_max, args.v_max)), 0.0
        th[k] = th[k - 1] + w * dt
        th_mid = 0.5 * (th[k - 1] + th[k])
        px[k] = px[k - 1] + 0.5 * (v + v_new) * math.cos(th_mid) * dt
        py[k] = py[k - 1] + 0.5 * (v + v_new) * math.sin(th_mid) * dt
        v = v_new
        v_out[k], w_out[k] = v, w
        if t[k] > t_ref[-1] and abs(v) < 1e-3 and abs(w) < 1e-3:
            end = k + 1
            break
    v_out[end - 1] = w_out[end - 1] = 0.0
    cut = slice(0, end)
    return {"t": t[cut], "x": px[cut], "y": py[cut], "theta": fc.wrap(th[cut]), "v": v_out[cut], "w": w_out[cut],
            "ref_x": rx[cut], "ref_y": ry[cut]}


def simulate(t_ref, X_ref, Y_ref, args):
    return generate_trajectory(t_ref, X_ref, Y_ref, args)


# ---------- Executability ----------

def body_clearance(x, y, th, args):
    """
    Smallest distance (m) from the robot's footprint to the stage edge (negative = partly off the stage); with
    --edge-margin (only the centre has to stay on the stage) from the robot's centre instead.
    """
    width, depth = fc.stage_size(args)
    if getattr(args, "edge_margin", None) is not None:
        return np.minimum.reduce([x, width - x, y, depth - y])
    c, s = np.cos(th), np.sin(th)
    half_x = 0.5 * (fc.ROBOT_LENGTH * np.abs(c) + fc.ROBOT_WIDTH * np.abs(s))
    half_y = 0.5 * (fc.ROBOT_LENGTH * np.abs(s) + fc.ROBOT_WIDTH * np.abs(c))
    return np.minimum.reduce([x - half_x, width - x - half_x, y - half_y, depth - y - half_y])


def exec_metrics(sim, args):
    """How easy the trajectory is to drive: smoothness, crawling, heading, direction changes, clearance."""
    t, v, w = sim["t"], sim["v"], sim["w"]
    acc = np.gradient(v, t)
    jerk = np.gradient(acc, t)
    s = np.sign(np.where(np.abs(v) > 0.01, v, 0.0))
    s = s[s != 0]
    switches = int(np.sum(s[1:] != s[:-1])) if len(s) > 1 else 0
    off_axis = np.degrees(np.abs(np.arctan(np.tan(sim["theta"]))))
    # Sustained crawling (at least 0.5 s at 0.1-3 cm/s); passing through low speeds while accelerating is fine
    crawl = (np.abs(v) > 1e-3) & (np.abs(v) < 0.03)
    min_len = int(round(0.5 / np.median(np.diff(t))))
    crawl_time = sum(len(r) for r in fc.runs(list(np.flatnonzero(crawl))) if len(r) >= min_len)
    return {
        "jerk_p99_ms3": round(float(np.percentile(np.abs(jerk), 99)), 1),
        "crawling_pct": round(crawl_time / len(t) * 100, 1),
        "heading_off_axis_p95_deg": round(float(np.percentile(off_axis, 95)), 1),
        "turning_rad_per_min": round(float(np.sum(np.abs(w[1:]) * np.diff(t)) / max(t[-1] - t[0], 1e-6) * 60), 1),
        "forward_backward_switches_per_min": round(switches / max(t[-1] - t[0], 1e-6) * 60, 1),
        "min_clearance_cm": round(float(np.min(body_clearance(sim["x"], sim["y"], sim["theta"], args))) * 100, 1),
    }


def run_plant(traj, args, p, rng, dt=0.02):
    """
    Drive `traj` with the follower on an imperfect Scout Mini: command latency, first-order motor lag, a deadzone
    for crawling commands, wheel slip while turning (slip, asymmetric left/right), a speed calibration error and
    heading noise. The follower only sees wheel odometry, which does not notice slip or the calibration error;
    with p["heading"] == "gyro" its heading comes from a gyro instead (true heading + a slowly drifting bias),
    as with a gyro on the robot. Returns the true pose arrays at the trajectory's times.
    """
    gyro = p.get("heading", "odom") == "gyro"
    bias = 0.0
    # The follower may accelerate as much as the short Task 3 gestures do (--gesture-accel / --gesture-alpha)
    a_max = max(args.a_max, getattr(args, "gesture_accel", args.a_max))
    alpha_max = max(args.alpha_max, getattr(args, "gesture_alpha", args.alpha_max))
    follower = Follower(traj, v_max=args.v_max, w_max=args.w_max, a_max=a_max, alpha_max=alpha_max,
                        lead=args.lead)
    queue = deque([(0.0, 0.0)] * max(0, int(round(p["latency"] / dt))))
    x0, y0, th0 = traj.start_pose
    true = [x0, y0, th0]
    odom = [x0, y0, th0]
    v_wheel = w_wheel = 0.0
    n = len(traj.t)
    out = np.empty((n, 3))
    out[0] = true
    for k in range(1, n):
        queue.append(follower.command(traj.t[k - 1], tuple(odom), dt))
        v_cmd, w_cmd = queue.popleft()
        if abs(v_cmd) < p["deadzone"] and abs(w_cmd) < 3 * p["deadzone"]:
            v_cmd = w_cmd = 0.0
        v_wheel += (v_cmd - v_wheel) * min(1.0, dt / p["tau"])
        w_wheel += (w_cmd - w_wheel) * min(1.0, dt / p["tau"])
        v_true = p["scale"] * v_wheel
        w_true = p["slip"] * (1 + math.copysign(p["asym"], w_wheel)) * w_wheel + p["noise"] * rng.normal()
        if gyro:
            bias += 0.002 * math.sqrt(dt) * rng.normal()  # gyro bias random walk (about 1 degree per minute)
            w_odom = (true[2] + w_true * dt + bias - odom[2]) / dt
        else:
            w_odom = w_wheel
        for pose, vv, ww in ((true, v_true, w_true), (odom, v_wheel, w_odom)):
            th_mid = pose[2] + 0.5 * ww * dt
            pose[0] += vv * math.cos(th_mid) * dt
            pose[1] += vv * math.sin(th_mid) * dt
            pose[2] += ww * dt
        out[k] = true
    return out


def execution_check(sim, args, runs=None, seed=0):
    """
    Monte Carlo test of how the trajectory would come out on a real Scout Mini (see run_plant), with the same
    follower of scout_follower.py. Returns a dict of scores (cm, %, s), or {} if skipped.
    """
    runs = args.exec_runs if runs is None else runs
    if runs <= 0:
        return {}
    traj = Trajectory(sim["t"], sim["x"], sim["y"], sim["theta"], sim["v"], sim["w"])
    rng = np.random.default_rng(seed)
    rms, worst, final, clear, lag = [], [], [], [], []
    vx_plan = np.gradient(sim["x"], sim["t"])
    for _ in range(runs):
        p = {"latency": rng.uniform(0.05, 0.2), "tau": rng.uniform(0.08, 0.2), "slip": rng.uniform(0.75, 1.0),
             "asym": rng.uniform(-0.05, 0.05), "scale": rng.uniform(0.97, 1.03), "deadzone": 0.02, "noise": 0.02,
             "heading": args.exec_heading}
        pose = run_plant(traj, args, p, rng)
        err = np.hypot(pose[:, 0] - sim["x"], pose[:, 1] - sim["y"])
        rms.append(np.sqrt(np.mean(err ** 2)))
        worst.append(err.max())
        final.append(err[-1])
        clear.append(body_clearance(pose[:, 0], pose[:, 1], pose[:, 2], args).min())
        vx_true = np.gradient(pose[:, 0], sim["t"])
        lags = range(-25, 26)
        cc = [np.dot(vx_plan[max(0, -l):len(vx_plan) - max(0, l)], vx_true[max(0, l):len(vx_true) - max(0, -l)])
              for l in lags]
        lag.append(lags[int(np.argmax(cc))] * 0.02)
    clear = np.array(clear)
    return {
        "exec_error_rms_cm": round(float(np.median(rms)) * 100, 1),
        "exec_error_max_p95_cm": round(float(np.percentile(worst, 95)) * 100, 1),
        "exec_error_end_p95_cm": round(float(np.percentile(final, 95)) * 100, 1),
        "exec_min_clearance_cm": round(float(clear.min()) * 100, 1),
        "exec_runs_off_stage_pct": round(float(np.mean(clear < 0)) * 100, 1),
        "exec_lag_s": round(float(np.median(lag)), 2),
    }


EXEC_HELP = {
    "jerk_p99_ms3": "jerk of the planned motion, 99th percentile (lower = smoother, fewer jolts)",
    "crawling_pct": "time spent crawling at 0.1-3 cm/s for 0.5 s or longer, where real motors stall or stutter "
                    "(lower = better)",
    "heading_off_axis_p95_deg": "how far the robot turns away from the left/right axis, 95th percentile (lower = "
                                "less turning, less wheel slip)",
    "turning_rad_per_min": "total turning per minute: wheel slip while turning is invisible to odometry, so less "
                           "turning = less drift on the real robot",
    "forward_backward_switches_per_min": "changes between driving forwards and backwards per minute",
    "min_clearance_cm": "closest the planned footprint (with --edge-margin: centre) gets to the stage edge",
    "exec_error_rms_cm": "simulated real robot (latency, motor lag, deadzone, wheel slip): typical distance from "
                         "the plan (median over runs)",
    "exec_error_max_p95_cm": "largest distance from the plan (95th percentile over runs)",
    "exec_error_end_p95_cm": "distance from the plan at the end (95th percentile over runs)",
    "exec_min_clearance_cm": "closest the simulated real robot's footprint (with --edge-margin: centre) gets to the "
                             "stage edge (worst run)",
    "exec_runs_off_stage_pct": "runs in which the simulated real robot leaves the stage (must be 0)",
    "exec_lag_s": "delay of the simulated real robot behind the plan (latency is compensated by --lead)",
}


# ---------- Running one variant ----------

def run_variant(name, title, compute, args):
    """Load, plan, generate the robot trajectory, score (incl. the execution check) and write everything."""
    inp = Path(args.inp)
    feat = fc.load_features(inp, args.mode)
    meas = fc.measure(feat, args)
    win = fc.window_frames(feat, args)
    if len(win) < 2:
        raise SystemExit("No frames in the selected time range")
    result = compute(feat, meas, win, args)
    sim = simulate(feat["time_s"][win], result["X"], result["Y"], args)
    scores = fc.evaluate(feat, meas, win, result["X"], result["Y"], sim, args)
    scores.update(exec_metrics(sim, args))
    print("Execution check on a simulated imperfect Scout Mini ...")
    scores.update(execution_check(sim, args))
    out_dir = inp / "floor_variants" / name
    fc.write_outputs(out_dir, name, feat, meas, win, result, sim, scores, args)
    fc.print_scores(name, scores)
    if not args.no_video:
        video = out_dir / f"floor_{args.mode}.mp4"
        print("Rendering video ...")
        fc.render_variant_video(video, inp, feat, meas, win, result, sim, title, args)
        print(f"Wrote {video}")
    print(f"Outputs in {out_dir}")
    return feat, meas, win, result, sim, scores
