"""
Task 3: the robot as Jerry, beyond his position. Two layers on top of the Task 2 path, which stays unchanged
(events and facing change HOW the robot moves, never WHERE):

Facing (robot_facing.py): the robot turns around on the spot where there is time, so it drives nose first the way
Jerry runs instead of backwards.

Events, detected from what Task 1 and 2 already provide (Jerry's measured sideways position and its Kalman
velocity in Jerry sizes per second, his standing-still phases and the shape of his mask):
  startle  he stops dead after running or bolts from standing: faster than --ev-fast within half a second of
           standing (>= 0.6 s), covering >= 0.75 of his size, with a reliable mask around it (mostly tracked, size
           steady within 2x), so that mask flicker does not trigger it
  steps    slow steps: he moves slowly but steadily (0.5-2.5 sizes/s, not standing) for at least a second, e.g.
           sneaking, creeping or pushing something heavy
  gesture  he stands upright for at least 1.25 s while his body moves back and forth (upper body against feet, mask
           shape): talking, waving, teasing; lying down, peeking or one change of posture does not count
  windup   he stands upright for at least a second with his body moving (one change of posture is enough), then runs
           off fast within a second (faster than --ev-fast, covering >= 1.5 of his size); replaces a startle before
           the same bolt

Robot motions, all on the spot or as a different rhythm of the same path:
  startle  a big quick twist on the spot (up to +-20 deg) while the robot stands: after a dead stop, followed by a
           shiver; before a bolt, early enough to leave time for turning around towards the run
  steps    stop-and-go steps (short moves with pauses) instead of a slow glide, same distance
  gesture  fidget: left/right wiggles on the spot (up to +-10 deg, 0.7 Hz) for as long as Jerry gestures, wherever
           the robot stands still in that time (--fidget-max caps it)
  windup   pulls back a few centimetres against the run direction and comes forward again, ending where and when
           the run starts
Turns on the spot are symmetric (no net rotation). Short gestures may use --gesture-accel and --gesture-alpha
instead of the normal limits; speed and turn rate stay limited, and floor_robot.execution_check tests the result
like any path.
"""
import json
from pathlib import Path

import numpy as np

import floor_common as fc
import floor_robot as fr
import robot_facing as rf

# kind: (label, BGR colour, robot motion)
EVENTS = {
    "startle": ("startle", (70, 70, 255), "twist + shiver"),
    "steps": ("slow steps", (120, 230, 120), "stop-and-go"),
    "gesture": ("gesturing", (255, 190, 70), "fidget"),
    "windup": ("wind-up", (40, 160, 255), "pull back, then go"),
}


def add_event_args(p):
    fr.add_arg(p, "--events", nargs="+", default=list(EVENTS), choices=list(EVENTS), help="event kinds to use")
    fr.add_arg(p, "--no-facing", dest="facing", action="store_false",
               help="no facing layer (the robot keeps its nose towards the audience's right)")
    fr.add_arg(p, "--ev-fast", type=float, default=3.0, help="Jerry's speed (sizes/s) that counts as running")
    fr.add_arg(p, "--ev-slow", type=float, default=0.7, help="Jerry's speed (sizes/s) below which he stands")
    fr.add_arg(p, "--ev-gesture", type=float, default=0.15,
               help="body motion while standing above which Jerry counts as gesturing")
    fr.add_arg(p, "--ev-wiggle", type=float, default=0.08,
               help="back-and-forth part of that body motion (a change of posture does not count) needed as well")
    fr.add_arg(p, "--ev-upright", type=float, default=0.9,
               help="smallest median height/width of Jerry's mask for gesturing (lying or peeking does not count)")
    fr.add_arg(p, "--fidget-max", type=float, default=0.0,
               help="longest fidget per gesture in seconds (0 = as long as Jerry gestures); every wiggle adds a little "
                    "heading drift that wheel odometry cannot see, so cap it for long runs without a gyro")
    fr.add_arg(p, "--windup-back", type=float, default=0.08,
               help="largest pull-back (m) of the wind-up before a bolt")
    fr.add_arg(p, "--gesture-accel", type=float, default=1.5, help="acceleration limit (m/s^2) of short gestures")
    fr.add_arg(p, "--gesture-alpha", type=float, default=8.0,
               help="angular acceleration limit (rad/s^2) of the startle twist and shiver")


# ---------- Detection ----------

def mask_shape(inp, feat):
    """Height and width (pixels) of the bounding box of Jerry's mask per frame, NaN without a mask. Cached."""
    inp = Path(inp)
    files = sorted((inp / "masks").glob("shot_*.npz"))
    signature = json.dumps([1, len(feat["time_s"]), [(f.name, f.stat().st_size, int(f.stat().st_mtime)) for f in files]])
    cache = inp / "floor_variants" / "cache_shape.npz"
    if cache.exists():
        d = np.load(cache)
        if str(d["signature"]) == signature:
            return d["h"], d["w"]
    n = len(feat["time_s"])
    h, w = np.full(n, np.nan), np.full(n, np.nan)
    for sid, (a, b) in enumerate(feat["shots"]):
        masks = fc.load_shot_masks(inp, sid)
        if masks is None:
            continue
        rows, cols = masks.any(axis=2), masks.any(axis=1)
        for i in range(a, b):
            r, c = np.flatnonzero(rows[i - a]), np.flatnonzero(cols[i - a])
            if len(r):
                h[i], w[i] = r[-1] - r[0] + 1, c[-1] - c[0] + 1
    cache.parent.mkdir(exist_ok=True)
    np.savez_compressed(cache, signature=signature, h=h, w=w)
    return h, w


def jerry_velocity(feat, meas, args):
    """Jerry's sideways velocity in sizes/s (Kalman smoother, no deadband), NaN where he is not usable."""
    vx = np.full(len(feat["time_s"]), np.nan)
    for run in fc.runs(list(np.flatnonzero(np.isfinite(meas["x_meas"])))):
        if len(run) >= 3:
            _, vx[run] = fc.rts_smooth(feat["time_s"][run], meas["x_meas"][run], args.q_x, args.r_x)
    return vx


def detect_events(feat, meas, args):
    """List of events (dicts: kind, label, t0, t1, frame0, frame1, dir, ...) over the whole clip, sorted by time."""
    fps = float(feat["meta"]["fps"])
    t, shot = feat["time_s"], feat["shot"]
    n = len(t)
    vx = jerry_velocity(feat, meas, args)
    ok = np.isfinite(vx)
    sp = np.where(ok, np.abs(vx), 0.0)
    slow = ok & (sp < args.ev_slow)
    resting = slow | (ok & meas["still"])
    x = meas["x_meas"]
    usable = np.isfinite(x)
    pre, post = int(round(0.6 * fps)), int(round(0.5 * fps))
    found = []

    def add(kind, f0, f1, direction=0.0, **extra):
        found.append({"kind": kind, "label": EVENTS[kind][0], "t0": float(t[f0]), "t1": float(t[f1]),
                      "frame0": int(f0), "frame1": int(f1), "dir": float(direction), **extra})

    def frames(i0, i1, ref):
        return [j for j in range(max(0, i0), min(n - 1, i1) + 1) if shot[j] == shot[ref]]

    def reliable(i0, i1, ref):
        """At least 75 % tracked, mask size steady within 2x."""
        fr_ = frames(i0, i1, ref)
        tracked = [j for j in fr_ if usable[j]]
        if len(tracked) < 0.75 * len(fr_):
            return False
        sizes = feat["size"][tracked]
        return sizes.max() / sizes.min() <= 2.0

    def moved(i0, i1, ref):
        """Jerry's sideways displacement (sizes) between the first and last tracked frame in [i0, i1]."""
        tracked = [j for j in frames(i0, i1, ref) if usable[j]]
        return x[tracked[-1]] - x[tracked[0]] if len(tracked) >= 2 else 0.0

    last = -n
    for i in range(pre, n - pre):
        if i < last + 2 * fps:
            continue
        # startle (bolt): resting, the first fast-ish frame, running within half a second
        if (resting[i - pre:i].all() and ok[i] and not slow[i] and slow[i - 1] and ok[i:i + post].sum() >= 2
                and shot[i - pre] == shot[i + post - 1]):
            peak = i + int(np.argmax(sp[i:i + post]))
            d = np.sign(vx[peak])
            if (sp[peak] > args.ev_fast and d * moved(i, i + post, i) >= 0.75 and abs(moved(i - pre, i - 1, i)) < 0.3
                    and reliable(i - pre, i + post, i)):
                add("startle", i, i, d, when="before")
                last = i
                continue
        # startle (stop): running in the last half second, the first slow frame, resting for at least 0.6 s
        if (resting[i:i + pre].all() and slow[i] and ok[i - 1] and not slow[i - 1] and ok[i - post:i].sum() >= 2
                and shot[i - post] == shot[i + pre - 1]):
            peak = i - post + int(np.argmax(sp[i - post:i]))
            d = np.sign(vx[peak])
            if (sp[peak] > args.ev_fast and d * moved(i - post, i, i) >= 0.75 and abs(moved(i, i + pre - 1, i)) < 0.3
                    and reliable(i - post, i + pre, i)):
                add("startle", i, i, d, when="after")
                last = i
    for run in fc.runs(list(np.flatnonzero(ok & ~meas["still"] & (sp > 0.5) & (sp < 2.5)))):
        if len(run) >= fps and shot[run[0]] == shot[run[-1]]:
            add("steps", run[0], run[-1], np.sign(np.mean(vx[run])))
    h, w = mask_shape(args.inp, feat)
    aspect = h / w
    body = (feat["u"] - feat["u_low"]) / feat["size"]

    def wiggle_part(values):
        """The back-and-forth part of a series: minus its running median over about a second."""
        filled = np.where(np.isfinite(values), values, np.nanmedian(values))
        return filled - fc.median_filter(filled, int(fps) | 1)

    def body_motion(run):
        """
        (moves, wiggles, activity) over the frames `run`. moves: Jerry is upright (a lying or peeking Jerry has no
        clear upper body and feet, so the measures below jump without him moving) and his body moves (upper body
        against feet, mask shape); wiggles: also back and forth rather than one change of posture.
        """
        log_aspect = np.log(aspect[run])
        activity = float(np.nanstd(body[run]) + np.nanstd(log_aspect))
        wiggle = float(np.nanstd(wiggle_part(body[run])) + np.nanstd(wiggle_part(log_aspect)))
        moves = np.nanmedian(aspect[run]) >= args.ev_upright and activity > args.ev_gesture
        return moves, moves and wiggle > args.ev_wiggle, activity

    for run in fc.runs(list(np.flatnonzero(ok & meas["still"]))):
        if len(run) >= 1.25 * fps:
            _, wiggles, activity = body_motion(run)
            if wiggles:
                add("gesture", run[0], run[-1], activity=round(activity, 3))
    # wind-up: he stands for at least a second with his body moving, then runs off fast within a second
    for run in fc.runs(list(np.flatnonzero(ok & meas["still"]))):
        end = run[-1]
        if len(run) < fps or end + 1 >= n:
            continue
        after = [j for j in range(end + 1, min(n, end + 1 + int(fps))) if shot[j] == shot[end] and ok[j]]
        if len(after) < 2:
            continue
        tail = run[-int(fps):]
        moves, _, activity = body_motion(tail)  # a wind-up may be one change of posture (crouching, leaning back)
        peak = max(after, key=lambda j: sp[j])
        d = np.sign(vx[peak])
        span = frames(tail[0], after[-1], end)
        tracked = sum(usable[j] for j in span) >= 0.75 * len(span)
        if moves and sp[peak] > args.ev_fast and d * moved(end, after[-1], end) >= 1.5 and tracked:
            add("windup", tail[0], end + 1, d, launch=float(t[end + 1]), activity=round(activity, 3))
    events = [e for e in found if e["kind"] in args.events]
    # A wind-up replaces a startle before the same bolt
    launches = [e["launch"] for e in events if e["kind"] == "windup"]
    events = [e for e in events if not (e["kind"] == "startle" and e["when"] == "before"
                                        and any(abs(e["t0"] - w) <= 1.5 for w in launches))]
    # A gesture does not overlap a startle or a wind-up: it is cut back around it
    startles = [(e["t0"] - 1.2, e["t0"] + 2.0) for e in events if e["kind"] == "startle"]
    startles += [(w - 1.6, w + 0.5) for w in launches]
    out = [e for e in events if e["kind"] != "gesture"]
    for e in (e for e in events if e["kind"] == "gesture"):
        pieces = [(e["t0"], e["t1"])]
        for b0, b1 in startles:
            pieces = [q for p0, p1 in pieces for q in ((p0, min(p1, b0)), (max(p0, b1), p1)) if q[1] - q[0] > 0]
        if pieces:
            p0, p1 = max(pieces, key=lambda q: q[1] - q[0])
            if p1 - p0 >= 1.0:
                out.append({**e, "t0": p0, "t1": p1})
    return sorted(out, key=lambda e: e["t0"])


# ---------- Motions ----------

def stop_and_go(n, distance, dt, move=(0.15, 0.35, 0.35, 0.15), pause=3):
    """Velocity over n frames that covers `distance` in stop-and-go steps (4 frames moving, `pause` frames still)."""
    v = np.zeros(n)
    period = len(move) + pause
    steps = max(1, n // period)
    for s in range(steps):
        a = s * period
        v[a:a + len(move)] = np.array(move) * distance / steps / dt
    return v


def make_steps_hook(events, feat, win):
    """velocity_hook for floor_robot.plan_scenes: slow-step frames get stop-and-go steps over the same distance."""
    dt = 1.0 / float(feat["meta"]["fps"])
    t_win = feat["time_s"][win]
    steps = [(int(np.searchsorted(t_win, e["t0"])), int(np.searchsorted(t_win, e["t1"], side="right")) - 1)
              for e in events if e["kind"] == "steps"]

    def hook(a0, a1, VX, k):
        VX = VX.copy()
        for j0, j1 in steps:
            lo, hi = max(j0, a0), min(j1, a1)
            if hi - lo + 1 < 8:
                continue
            seg = slice(lo - a0, hi - a0 + 1)
            distance = VX[seg].sum() * dt
            if abs(distance) >= 0.05:  # a few centimetres are not worth stepping
                VX[seg] = stop_and_go(hi - lo + 1, distance, dt)
        return VX
    return hook


def add_turns(sim, events, args, busy=()):
    """
    Turns on the spot (heading offsets), only where the robot stands still and is not turning around (busy), all
    symmetric (no net rotation):
      gesture  fidget: wiggles for as long as Jerry gestures (every still stretch gets the whole cycles that fit)
      startle  a big quick twist (out and back), after Jerry stops dead (then a shiver) or before he bolts
    Amplitudes are capped by the turn-rate and angular-acceleration limits. Changes sim in place; returns the
    gestures for display.
    """
    t, v = sim["t"], sim["v"]
    still = np.abs(v) < 0.01  # standing (a few mm/s of creep are negligible while turning)
    for b0, b1 in busy:
        still &= ~((t >= b0 - 0.1) & (t <= b1 + 0.1))
    shown = []
    for e in events:
        if e["kind"] == "gesture":
            a1 = min(e["t1"], e["t0"] + args.fidget_max) if args.fidget_max > 0 else e["t1"]
            idx = np.flatnonzero((t >= e["t0"]) & (t <= a1) & still)
            for run in fc.runs(list(idx)):
                shown += wiggle(sim, run, np.radians(10), 0.7, "fidget", args.alpha_max, args)
        elif e["kind"] == "startle":
            # 1 s twist + 1.4 s shiver, after the stop or ending at the bolt, in the longest still stretch there
            a0, a1 = (e["t0"], e["t0"] + 2.6) if e["when"] == "after" else (e["t0"] - 2.6, e["t0"])
            runs = fc.runs(list(np.flatnonzero((t >= a0) & (t <= a1) & still)))
            if not runs:
                continue
            run = max(runs, key=len)
            if t[run[-1]] - t[run[0]] < 0.8:
                continue
            twist = [j for j in run if t[j] <= t[run[0]] + 1.0]
            shown += wiggle(sim, twist, np.radians(20), 1.0, "twist", args.gesture_alpha, args, half=True,
                            sign=-e["dir"] or 1.0)
            # After a dead stop he shivers; before a bolt the time after the twist stays free (to turn around and go)
            rest = [j for j in run if t[run[0]] + 1.05 < t[j] <= t[run[0]] + 2.4]
            if e["when"] == "after" and len(rest) > 2:
                shown += wiggle(sim, rest, np.radians(5), 1.5, "shiver", args.gesture_alpha, args)
    return shown


def add_windups(sim, events, args):
    """
    Wind-up before a bolt: in the still stretch right before the run, the robot pulls back against the run direction
    and comes forward again (one smooth hump, minimum-jerk out and back, up to 1.2 s and --windup-back metres, capped
    by --gesture-accel and 4x --jerk-max), ending where and when the run starts, so the path stays the same. Changes
    sim in place; returns [(label, t0, t1)].
    """
    t = sim["t"]
    still = np.abs(sim["v"]) < 0.01
    shown = []
    for e in events:
        idx = np.flatnonzero((t >= e["launch"] - 2.0) & (t <= e["launch"] + 0.5) & still)
        # the last stretch long enough before the launch (a speed zero crossing in the run itself does not count)
        runs = [r for r in fc.runs(list(idx)) if t[r[-1]] - t[r[0]] >= 0.6]
        if not runs:
            continue
        run = np.array(runs[-1])
        run = run[t[run] >= t[run[-1]] - 1.2]
        length = t[run[-1]] - t[run[0]]
        half = length / 2
        back = min(args.windup_back, 0.9 * args.gesture_accel * half ** 2 / 5.774,
                   0.9 * 4 * args.jerk_max * half ** 3 / 60)
        cos = np.cos(sim["theta"][run])
        if length < 0.6 or back < 0.02 or np.abs(cos).min() < 0.9:
            continue
        tau = t[run] - t[run[0]]
        s_x = -e["dir"] * back * np.minimum(fc.min_jerk(tau / half), fc.min_jerk((length - tau) / half))
        s = s_x / cos  # along the robot's heading, which faces the left/right axis
        sim["x"][run] += s_x
        sim["y"][run] += s * np.sin(sim["theta"][run])
        sim["v"][run] += np.gradient(s, t[run])
        shown.append(("wind-up", float(t[run[0]]), float(t[run[-1]])))
    return shown


def wiggle(sim, run, amp, freq, label, alpha_max, args, half=False, sign=1.0):
    """
    Add whole wiggle cycles (or, with half, one turn out and back: sin^2) over the still stretch `run` (sample
    indices) of sim, capped by the turn-rate limit and `alpha_max`; returns [(label, t0, t1)].
    """
    t = sim["t"]
    duration = t[run[-1]] - t[run[0]]
    tau = t - t[run[0]]
    if half:
        length = duration
        inside = (tau >= 0) & (tau <= length)
        offset = np.where(inside, sign * np.sin(np.pi * np.clip(tau / length, 0, 1)) ** 2, 0.0)
    else:
        cycles = int(duration * freq)
        if cycles < 1:
            return []
        length = cycles / freq
        inside = (tau >= 0) & (tau <= length)
        ramp = min(0.6, length / 3)
        env = np.minimum(fc.min_jerk(tau / ramp), fc.min_jerk((length - tau) / ramp))
        offset = np.where(inside, np.sin(2 * np.pi * freq * tau) * env, 0.0)
    w_off = np.gradient(offset, t)
    alpha_off = np.abs(np.gradient(w_off, t))[inside].max()
    alpha_now = np.abs(np.gradient(sim["w"], t))[inside].max()
    w_now = np.abs(sim["w"])[inside].max()
    amp = min(amp, 0.9 * (alpha_max - alpha_now) / alpha_off, 0.9 * (args.w_max - w_now) / np.abs(w_off).max())
    if amp < np.radians(1.5):
        return []
    sim["theta"] = fc.wrap(sim["theta"] + amp * offset)
    sim["w"] = sim["w"] + amp * w_off
    return [(label, float(t[run[0]]), float(t[run[0]] + length))]


def compute_with_events(variant, feat, meas, win, args, events, dt=0.02):
    """
    Run a Task 2 variant with Task 3: slow steps reshape the planned velocity (same path), the trajectory is generated
    (slow steps may use --gesture-accel), then the startle twists and wind-ups, the facing layer's turns around (in the
    standing time left) and the fidgets are added where the robot stands still. Returns the variant's result with
    "sim" and "gestures".
    """
    t_win = feat["time_s"][win]
    in_win = [e for e in events if e["t1"] >= t_win[0] and e["t0"] <= t_win[-1]]
    args.velocity_hook = make_steps_hook(in_win, feat, win)
    try:
        r = variant.compute(feat, meas, win, args)
    finally:
        args.velocity_hook = None
    steps = [(e["t0"] - 0.2, e["t1"] + 0.4) for e in in_win if e["kind"] == "steps"]

    def limits(ts):
        a, j = np.full(len(ts), args.a_max), np.full(len(ts), args.jerk_max)
        for w0, w1 in steps:
            m = (ts >= w0) & (ts <= w1)
            a[m], j[m] = args.gesture_accel, 4 * args.jerk_max
        return a, j

    sim = fr.generate_trajectory(t_win, r["X"], r["Y"], args, limits=limits)
    shown = [("stop-and-go", e["t0"], e["t1"]) for e in in_win if e["kind"] == "steps"]
    # Startle twists first (they belong to a moment), then turning around in the time left, then fidgets
    startles = add_turns(sim, [e for e in in_win if e["kind"] == "startle"], args)
    startles += add_windups(sim, [e for e in in_win if e["kind"] == "windup"], args)
    busy = [(g0, g1) for _, g0, g1 in startles]
    # Time intervals without Jerry on screen: the robot may turn around during its repositioning moves there
    gone = ~np.isfinite(meas["x_meas"][win])
    half = 0.5 / float(feat["meta"]["fps"])
    gaps = [(t_win[r[0]] - half, t_win[r[-1]] + half) for r in fc.runs(list(np.flatnonzero(gone)))]
    # Time intervals in which Jerry stands still on screen: the robot may turn around there if it stands too
    standing = [(t_win[r[0]] - half, t_win[r[-1]] + half)
                for r in fc.runs(list(np.flatnonzero(meas["still"][win] & ~gone)))]
    turns = rf.apply_facing(sim, args, gaps=gaps, standing=standing, blocked=busy) if args.facing else []
    shown += startles + [("turning around", t0, t1) for t0, t1 in turns]
    shown += add_turns(sim, [e for e in in_win if e["kind"] == "gesture"], args, busy=busy + turns)
    r["sim"] = sim
    r["gestures"] = sorted(shown, key=lambda g: g[1])
    return r
