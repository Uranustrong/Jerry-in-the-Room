"""
Task 2: shared code for floor_path_center.py, floor_path_planned.py and compare_floor_paths.py.

Reads only the Task 1 output (frames/, masks/, shots.json, meta.json) and turns Jerry's movement into a path for
a Scout Mini on the stage (3 m wide x 2 m deep by default):
  1. Features    per frame from Jerry's mask: position, size, colour, "touches the frame border"; plus the
                 camera motion in world mode. Cached in <in>/floor_variants/cache_<mode>.npz.
  2. Measurement tracking slips (masks on Tom or objects) are ignored; Jerry's sideways position x and
                 distance z in Jerry sizes, his standing-still phases, and his reference velocity for scoring.
  3. Planning    movement blocks separated by gaps, cuts and standing phases; within a block the robot copies
                 Jerry's calmed velocity; the variants differ only in where each block starts (plan_scenes).
  4. Robot       a simulated Scout Mini (skid steer: drives forwards or backwards and turns in place, limited
                 speed, acceleration and turn rate) follows the planned path in real time.
  5. Scoring     how well the robot matches Jerry and how feasible / calm its motion is.

Stage coordinates: X = 0..width from the audience's left to right, Y = 0..depth from the audience (Y = 0) to the
screen (Y = depth). Jerry moving away from the camera = robot moving towards the screen. Heading 0 = facing +X,
i.e. parallel to the screen, so Jerry's typical left/right motion is plain forward/backward driving.
"""
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

# AgileX Scout Mini: about 0.61 x 0.58 m, skid steer with in-place rotation, top speed about 10 km/h.
# The limits below are deliberately far lower, for safety on a small stage.
ROBOT_LENGTH = 0.61
ROBOT_WIDTH = 0.58
ROBOT_COLOR = (80, 220, 80)
MASK_COLOR = (255, 144, 30)  # same blue as track_full.py (BGR)
TRAIL_COLOR = (0, 165, 255)
CACHE_VERSION = 4

ORB = cv2.ORB_create(nfeatures=1500)
MATCHER = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)


# ---------- Helpers ----------

def parse_time(s):
    """'hh:mm:ss', 'mm:ss' or seconds -> seconds (None -> 0)."""
    return sum(float(v) * 60 ** i for i, v in enumerate(reversed(s.split(":")))) if s else 0.0


def load_shot_masks(inp, sid):
    """Masks of one shot as a bool array (frames, h, w), or None if the shot was not tracked."""
    path = Path(inp) / "masks" / f"shot_{sid:03d}.npz"
    if not path.exists():
        return None
    d = np.load(path)
    return np.unpackbits(d["masks"], axis=-1, count=int(d["width"])).astype(bool)


def median_filter(values, k=5):
    r = k // 2
    padded = np.pad(values, r, mode="edge")
    return np.array([np.median(padded[i:i + k]) for i in range(len(values))])


def gaussian_smooth(values, sigma):
    if sigma <= 0 or len(values) < 3:
        return values
    r = max(1, int(3 * sigma + 0.5))
    kernel = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    return np.convolve(np.pad(values, r, mode="edge"), kernel, mode="valid")


def runs(indices):
    """Split sorted frame indices into runs of consecutive frames."""
    if not indices:
        return []
    out = [[indices[0]]]
    for i in indices[1:]:
        if i == out[-1][-1] + 1:
            out[-1].append(i)
        else:
            out.append([i])
    return out


# ---------- Camera motion ----------

def estimate_shift(g0, g1, m0, m1):
    """
    Background shift (dx, dy) in pixels from grey frame g0 to g1, ignoring Jerry's pixels (masks m0, m1).
    A camera pan to the right moves the background to the left, i.e. dx < 0.
    Returns (dx, dy, method) with method "orb", "phase" or "none".
    """
    kernel = np.ones((15, 15), np.uint8)
    allow0 = np.where(cv2.dilate(m0.astype(np.uint8), kernel) > 0, 0, 255).astype(np.uint8)
    allow1 = np.where(cv2.dilate(m1.astype(np.uint8), kernel) > 0, 0, 255).astype(np.uint8)
    kp0, d0 = ORB.detectAndCompute(g0, allow0)
    kp1, d1 = ORB.detectAndCompute(g1, allow1)
    if d0 is not None and d1 is not None and len(kp0) >= 10 and len(kp1) >= 10:
        matches = MATCHER.match(d0, d1)
        if len(matches) >= 10:
            p0 = np.float32([kp0[m.queryIdx].pt for m in matches])
            p1 = np.float32([kp1[m.trainIdx].pt for m in matches])
            _, inliers = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=3.0)
            if inliers is not None and inliers.sum() >= 10:
                d = (p1 - p0)[inliers.ravel() == 1]
                return float(np.median(d[:, 0])), float(np.median(d[:, 1])), "orb"
    # Flat cartoon backgrounds can have too few features: fall back to phase correlation,
    # with Jerry painted over in the background's mean grey value
    f0, f1 = g0.astype(np.float32), g1.astype(np.float32)
    for f, m in ((f0, m0), (f1, m1)):
        if m.any() and not m.all():
            f[m] = f[~m].mean()
    window = cv2.createHanningWindow((g0.shape[1], g0.shape[0]), cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(f0, f1, window)
    if response > 0.1:
        return float(dx), float(dy), "phase"
    return 0.0, 0.0, "none"


def estimate_camera(grey, a, b, masks=None):
    """
    Camera position (cam_x, cam_y) for frames [a, b) relative to frame a, from background shifts.
    grey(i) returns frame i in greyscale; masks (shot-local, optional) hide Jerry from the estimate.
    """
    n = b - a
    dx, dy = np.zeros(n), np.zeros(n)
    ok = np.ones(n, dtype=bool)
    prev = grey(a)
    empty = np.zeros(prev.shape, dtype=bool)
    for k in range(1, n):
        cur = grey(a + k)
        m0 = masks[k - 1] if masks is not None else empty
        m1 = masks[k] if masks is not None else empty
        dx[k], dy[k], how = estimate_shift(prev, cur, m0, m1)
        ok[k] = how != "none"
        prev = cur
    # Fast pans with motion blur make single frames fail: fill them from the neighbouring shifts
    # (linear interpolation) instead of assuming the camera stood still
    good = np.flatnonzero(ok)
    if len(good) >= 2:
        bad = np.flatnonzero(~ok)
        dx[bad] = np.interp(bad, good, dx[good])
        dy[bad] = np.interp(bad, good, dy[good])
    # Cartoon pans are almost always horizontal; isolated vertical jumps are mismatches
    # (often a large moving character), so keep only vertical motion that persists over several frames
    dy = median_filter(dy, 5)
    dy[np.abs(dy) < 2] = 0
    dx[0] = dy[0] = 0
    # A background shift of d means the camera moved by -d
    return -np.cumsum(dx), -np.cumsum(dy)


# ---------- Command line ----------

def add_common_args(p):
    p.add_argument("--in", dest="inp", default=str(ROOT / "outputs" / "full"), help="output folder of track_full.py")
    p.add_argument("--mode", default="world", choices=["world", "screen"],
                   help="world: compensate camera motion (default); screen: Jerry as seen on screen (baseline)")
    p.add_argument("--start", type=float, default=None, help="only use this part of the clip: start time in seconds")
    p.add_argument("--end", type=float, default=None, help="end time in seconds")
    p.add_argument("--focal", type=float, default=None, help="focal length in pixels (default: frame width)")
    p.add_argument("--stage-width", type=float, default=3.0, help="stage width in metres (left to right)")
    p.add_argument("--stage-depth", type=float, default=2.0, help="stage depth in metres (audience to screen)")
    p.add_argument("--safety", type=float, default=0.05, help="extra distance from the stage edge in metres")
    p.add_argument("--v-max", type=float, default=1.0, help="robot speed limit in m/s")
    p.add_argument("--a-max", type=float, default=1.0, help="robot acceleration limit in m/s^2")
    p.add_argument("--w-max", type=float, default=2.0, help="robot turn-rate limit in rad/s")
    p.add_argument("--alpha-max", type=float, default=4.0, help="robot angular acceleration limit in rad/s^2")
    p.add_argument("--depth-scale", type=float, default=0.5, help="scale of depth changes (1 = as measured)")
    p.add_argument("--no-slip-filter", dest="slip_filter", action="store_false",
                   help="use every Task 1 mask, even those that look like Tom or an object instead of Jerry")
    p.add_argument("--anchor", default="lower", choices=["lower", "centroid"],
                   help="point used for Jerry's sideways position: centre of his lower body (steady while he "
                        "gestures, default) or of the whole mask")
    p.add_argument("--still-window", type=float, default=0.75,
                   help="seconds over which Jerry's net displacement decides whether he is standing still")
    p.add_argument("--still-stop", type=float, default=0.3,
                   help="net displacement (Jerry sizes) below which he counts as standing still")
    p.add_argument("--still-start", type=float, default=0.5,
                   help="net displacement (Jerry sizes) above which he counts as moving again (hysteresis)")
    p.add_argument("--still-min", type=float, default=0.5, help="shortest standing phase in seconds")
    p.add_argument("--deadband", type=float, default=0.5,
                   help="soft deadband on Jerry's speed in Jerry sizes per second (removes small wiggles)")
    p.add_argument("--min-gap", type=float, default=0.5,
                   help="shortest time without Jerry (seconds) between two scenes; shorter gaps are bridged")
    p.add_argument("--min-standing", type=float, default=1.0,
                   help="shortest standing phase (seconds) that separates two movement blocks")
    p.add_argument("--align", type=float, default=0.4,
                   help="seconds kept free at the end of a gap for the robot to turn back parallel to the screen")
    p.add_argument("--reposition", type=float, default=0.8,
                   help="share of the speed and acceleration limits used for moves while Jerry is out of view")
    p.add_argument("--max-angle", type=float, default=25.0,
                   help="largest diagonal (degrees off the left/right axis) used to realise depth changes")
    p.add_argument("--fill", type=float, default=1.3, help="share of the speed limit used by fast movements")
    p.add_argument("--k-max", type=float, default=0.2, help="largest scale in metres per Jerry size")
    p.add_argument("--q-x", type=float, default=30.0,
                   help="Kalman smoother: lateral process noise (how quickly Jerry may change speed); lower = smoother")
    p.add_argument("--q-z", type=float, default=3.0, help="Kalman smoother: depth process noise; lower = smoother")
    p.add_argument("--r-x", type=float, default=0.3, help="Kalman smoother: lateral measurement noise, Jerry sizes")
    p.add_argument("--r-z", type=float, default=1.5, help="Kalman smoother: depth measurement noise, Jerry sizes")
    p.add_argument("--trail", type=float, default=2.0, help="trail length in the video, in seconds")
    p.add_argument("--no-video", action="store_true", help="skip the side-by-side video")


def stage_size(args):
    """(width, depth) of the stage in metres."""
    return np.array([args.stage_width, args.stage_depth])


def stage_centre(args):
    return stage_size(args) / 2


def workspace(args):
    """
    Area the robot's centre may use, as (lo, hi) arrays of (x, y): the stage minus half the robot's diagonal
    and a safety margin on every side.
    """
    margin = np.hypot(ROBOT_LENGTH, ROBOT_WIDTH) / 2 + args.safety
    return np.array([margin, margin]), stage_size(args) - margin


# ---------- 1. Features ----------

def load_features(inp, mode):
    """
    Per-frame features from the Task 1 output. Returns a dict of arrays over all frames plus "meta" entries.
    Cached; the cache is rebuilt when the masks change.
    """
    inp = Path(inp)
    meta = json.loads((inp / "meta.json").read_text())
    shots = json.loads((inp / "shots.json").read_text())["shots"]
    frame_names = sorted(f.name for f in (inp / "frames").glob("*.jpg"))
    mask_files = sorted((inp / "masks").glob("shot_*.npz"))
    signature = json.dumps([CACHE_VERSION, mode, len(frame_names), shots,
                            [(f.name, f.stat().st_size, int(f.stat().st_mtime)) for f in mask_files]])
    cache = inp / "floor_variants" / f"cache_{mode}.npz"
    if cache.exists():
        d = np.load(cache, allow_pickle=False)
        if str(d["signature"]) == signature:
            feat = {k: d[k] for k in d.files if k != "signature"}
            feat.update(meta=meta, shots=shots, frame_names=frame_names)
            return feat
    print(f"Computing features ({mode} mode) from {inp} ...")
    n = len(frame_names)
    h, w = cv2.imread(str(inp / "frames" / frame_names[0])).shape[:2]
    fps = meta["fps"]
    nan = np.full(n, np.nan)
    feat = {k: nan.copy() for k in ("u", "u_low", "v", "size", "cam_x", "cam_y", "lab_l", "lab_a", "lab_b")}
    feat["visible"] = np.zeros(n, dtype=bool)
    feat["edge"] = np.zeros(n, dtype=bool)
    feat["shot"] = np.zeros(n, dtype=int)
    feat["time_s"] = parse_time(meta["start"]) + np.arange(n) / fps
    feat["hw"] = np.array([h, w])

    def grey(i):
        return cv2.cvtColor(cv2.imread(str(inp / "frames" / frame_names[i])), cv2.COLOR_BGR2GRAY)

    for sid, (a, b) in enumerate(shots):
        feat["shot"][a:b] = sid
        masks = load_shot_masks(inp, sid)
        if masks is None:
            continue
        for i in range(a, b):
            m = masks[i - a]
            if m.any():
                ys, xs = np.nonzero(m)
                feat["u"][i], feat["v"][i] = xs.mean(), ys.mean()
                # Centre of the lower body (bottom 35% of the mask): barely moves when Jerry waves his arms,
                # turns his head or talks while standing
                cut = ys.min() + 0.65 * (ys.max() - ys.min())
                feat["u_low"][i] = xs[ys >= cut].mean()
                feat["size"][i] = np.sqrt(len(xs))
                feat["edge"][i] = m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any()
                feat["visible"][i] = True
                # Median colour of the masked pixels (CIE Lab), to spot masks that are not Jerry
                lab = cv2.cvtColor(cv2.imread(str(inp / "frames" / frame_names[i])), cv2.COLOR_BGR2LAB)
                feat["lab_l"][i], feat["lab_a"][i], feat["lab_b"][i] = np.median(lab[m], axis=0)
        if mode == "world":
            feat["cam_x"][a:b], feat["cam_y"][a:b] = estimate_camera(grey, a, b, masks)
        else:
            feat["cam_x"][a:b] = feat["cam_y"][a:b] = 0.0
        print(f"  shot {sid}: {int(feat['visible'][a:b].sum())}/{b - a} frames with Jerry")
    cache.parent.mkdir(exist_ok=True)
    np.savez_compressed(cache, signature=signature, **feat)
    feat.update(meta=meta, shots=shots, frame_names=frame_names)
    return feat


# ---------- 2. Robust measurement ----------

def color_slips(feat, chroma_low=0.7, chroma_high=1.55, dark=0.45, min_size=28):
    """
    Masks whose colour does not look like Jerry. Jerry is a saturated orange-brown; the typical slips (Tom,
    his ears, table legs) are much greyer (lower chroma) or much darker. Scene lighting mostly changes the
    lightness, so lightness alone only counts when it is very low. References are the clip-wide medians,
    which are dominated by correct frames. Tiny masks (below `min_size` px, e.g. Jerry far away in a shadow)
    are not judged: a colour over a few hundred pixels is unreliable.
    """
    vis = feat["visible"]
    a, b = feat["lab_a"] - 128, feat["lab_b"] - 128
    chroma = np.hypot(a, b)
    ref_c = np.median(chroma[vis])
    ref_l = np.median(feat["lab_l"][vis])
    with np.errstate(invalid="ignore"):
        off = (chroma < chroma_low * ref_c) | (chroma > chroma_high * ref_c) | (feat["lab_l"] < dark * ref_l)
        off &= feat["size"] >= min_size
    return vis & off


def detect_slips(feat, jump_sizes=3.0, size_jump=2.5):
    """
    Frames where Task 1's mask is probably not Jerry (it slipped onto Tom or an object). Task 1 is not changed;
    these frames are simply treated as "Jerry not visible". Two cues:
      colour    the mask is much greyer, much more saturated or much darker than Jerry usually is (color_slips)
      teleport  the mask jumps by more than `jump_sizes` Jerry sizes per frame or changes its size by more than
                `size_jump` x between two frames; the piece of the run after such a jump is discarded when
                its typical size is off by more than `size_jump` x from the rest of the shot or a third of it
                has the wrong colour (Jerry does change size, so only extreme changes count)
    Returns a bool array over all frames.
    """
    n = len(feat["time_s"])
    slip = np.zeros(n, dtype=bool)
    vis = feat["visible"]
    if vis.sum() < 10:
        return slip
    wrong_color = color_slips(feat)
    slip |= wrong_color
    for a, b in feat["shots"]:
        frames = [i for i in range(a, b) if vis[i]]
        good = [i for i in frames if not wrong_color[i]]
        if len(frames) < 3 or not good:
            continue
        shot_size = np.median(feat["size"][good])
        world_u = feat["u"] + feat["cam_x"]
        world_v = feat["v"] + feat["cam_y"]
        pieces = [[frames[0]]]
        for p_, i in zip(frames[:-1], frames[1:]):
            s0, s1 = feat["size"][p_], feat["size"][i]
            jump = np.hypot(world_u[i] - world_u[p_], world_v[i] - world_v[p_]) / min(s0, s1)
            if jump > jump_sizes * (i - p_) or max(s0, s1) / min(s0, s1) > size_jump:
                pieces.append([i])
            else:
                pieces[-1].append(i)
        if len(pieces) == 1:
            continue
        for piece in pieces:
            size_off = max(np.median(feat["size"][piece]) / shot_size, shot_size / np.median(feat["size"][piece]))
            if size_off > size_jump or wrong_color[piece].mean() > 0.33:
                slip[piece] = True
    return slip

def robust_log_size(log_size, frames, edge, fps, outlier_ratio):
    """
    Clean Jerry's (log) mask size over the visible frames of one shot: sizes of masks touching the frame border
    are unreliable (Jerry partly outside), and sizes off by more than `outlier_ratio` from the local median
    (occlusion, squash, objects in his hands, tracking slips) are replaced by that median.
    """
    good = ~edge
    if good.sum() >= 2:
        log_size = log_size.copy()
        log_size[~good] = np.interp(frames[~good], frames[good], log_size[good])
    window = max(5, int(fps) | 1)
    local = median_filter(log_size, window)
    outliers = np.abs(log_size - local) > np.log(outlier_ratio)
    out = log_size.copy()
    out[outliers] = local[outliers]
    return out


def measure(feat, args, outlier_ratio=1.35, smooth_s=0.1, ref_smooth_s=0.25):
    """
    Robust per-frame measurements over the usable frames (Jerry sizes), NaN elsewhere:
      x_meas  lateral position: starts at the screen position, then integrated from (du + camera pan) / size
      z_meas  distance to the camera: focal / cleaned size (depth-scale is NOT applied here)
      vx_ref  Jerry's sideways velocity in Jerry sizes per second, lightly smoothed; the reference for scoring
      slip    frames ignored as tracking slips; still: frames where Jerry stands still
    Each shot starts again from Jerry's screen position.
    """
    n = len(feat["time_s"])
    fps = float(feat["meta"]["fps"])
    h, w = feat["hw"]
    focal = args.focal or w
    out = {k: np.full(n, np.nan) for k in ("x_meas", "z_meas", "vx_ref")}
    out["slip"] = detect_slips(feat) if getattr(args, "slip_filter", True) else np.zeros(n, dtype=bool)
    usable = feat["visible"] & ~out["slip"]
    anchor = feat["u_low"] if getattr(args, "anchor", "lower") == "lower" else feat["u"]
    cam_x = camera_deadband(feat)
    for sid, (a, b) in enumerate(feat["shots"]):
        vis = np.array([i for i in range(a, b) if usable[i]])
        if len(vis) < 2:
            continue
        log_size = robust_log_size(np.log(feat["size"][vis]), vis, feat["edge"][vis], fps, outlier_ratio)
        size = np.empty(len(vis))
        pos = 0
        for run in runs(list(vis)):
            size[pos:pos + len(run)] = np.exp(gaussian_smooth(log_size[pos:pos + len(run)], smooth_s * fps))
            pos += len(run)
        world_u = anchor[vis] + cam_x[vis]
        x = np.empty(len(vis))
        x[0] = (anchor[vis[0]] - w / 2) / size[0]
        for k in range(1, len(vis)):
            x[k] = x[k - 1] + (world_u[k] - world_u[k - 1]) / ((size[k] + size[k - 1]) / 2)
        out["x_meas"][vis], out["z_meas"][vis] = x, focal / size
        pos = 0
        for run in runs(list(vis)):
            sl = slice(pos, pos + len(run))
            pos += len(run)
            if len(run) >= 3:
                out["vx_ref"][run] = gaussian_smooth(np.gradient(x[sl], feat["time_s"][run]), ref_smooth_s * fps)
    out["still"] = detect_still(feat, out, args)
    return out


def camera_deadband(feat, threshold=1.0):
    """Camera position with frame-to-frame shifts below `threshold` pixels set to zero (estimation noise)."""
    cam = feat["cam_x"].copy()
    for a, b in feat["shots"]:
        seg = cam[a:b]
        if len(seg) < 2 or not np.isfinite(seg).all():
            continue
        steps = np.diff(seg)
        steps[np.abs(steps) < threshold] = 0.0
        cam[a:b] = seg[0] + np.concatenate([[0.0], np.cumsum(steps)])
    return cam


def detect_still(feat, meas, args):
    """
    Frames where Jerry stands (almost) still, e.g. while talking or gesturing. Decided by his net sideways
    displacement over --still-window seconds: gesturing makes the measured position wobble back and forth,
    but it gets nowhere. Hysteresis (--still-stop / --still-start) prevents flickering, and standing phases
    shorter than --still-min seconds are ignored. Only the sideways position counts: depth is too noisy, and
    the robot only changes depth while moving sideways anyway.
    """
    n = len(feat["time_s"])
    fps = float(feat["meta"]["fps"])
    still = np.zeros(n, dtype=bool)
    half = max(1, int(round(getattr(args, "still_window", 0.75) * fps / 2)))
    stop = getattr(args, "still_stop", 0.3)
    start = getattr(args, "still_start", 0.5)
    min_len = max(1, int(round(getattr(args, "still_min", 0.5) * fps)))
    for run in runs(list(np.flatnonzero(np.isfinite(meas["x_meas"])))):
        if len(run) < 3:
            continue
        x = meas["x_meas"][run]
        m = len(run)
        disp = np.empty(m)
        for k in range(m):
            lo_k, hi_k = max(0, k - half), min(m - 1, k + half)
            # scale up near the ends of a run, where the window is cut short
            disp[k] = abs(x[hi_k] - x[lo_k]) * (2 * half) / max(hi_k - lo_k, 1)
        state = disp[0] < stop
        flags = np.zeros(m, dtype=bool)
        for k in range(m):
            if state and disp[k] > start:
                state = False
            elif not state and disp[k] < stop:
                state = True
            flags[k] = state
        for seg in runs(list(np.flatnonzero(flags))):
            if len(seg) < min_len:
                flags[seg] = False
        still[np.array(run)] = flags
    return still


def calm_motion(t, pos, vel, still, deadband):
    """
    Remove small motions from one run: speeds below `deadband` become 0 and larger ones are reduced by it
    (no jump in speed), the speed is exactly 0 while Jerry stands still, and the position is rebuilt from the
    calmed speed so that position and speed stay consistent (no jumps).
    """
    v = np.sign(vel) * np.maximum(0.0, np.abs(vel) - deadband)
    v[still] = 0.0
    p = np.empty_like(pos)
    p[0] = pos[0]
    p[1:] = pos[0] + np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(t))
    return p, v


def rts_smooth(t, y, q, r, gate=3.0):
    """
    Constant-velocity Kalman filter + Rauch-Tung-Striebel smoother for one series. The backward pass sees the
    whole run (past and future), so it adds no lag and estimates a smooth velocity along with the position.
    q: process noise (acceleration spectral density), r: measurement standard deviation.
    Innovations beyond `gate` standard deviations are down-weighted (robust to outliers).
    Returns (position, velocity).
    """
    n = len(y)
    x_f = np.zeros((n, 2))
    p_f = np.zeros((n, 2, 2))
    x_p = np.zeros((n, 2))
    p_p = np.zeros((n, 2, 2))
    r2 = r * r
    for k in range(n):
        if k == 0:
            x_p[k] = (y[0], 0.0)
            p_p[k] = np.diag([r2, 100.0])
        else:
            dt = t[k] - t[k - 1]
            f = np.array([[1.0, dt], [0.0, 1.0]])
            qm = q * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
            x_p[k] = f @ x_f[k - 1]
            p_p[k] = f @ p_f[k - 1] @ f.T + qm
        innov = y[k] - x_p[k, 0]
        s = p_p[k, 0, 0] + r2
        rk = r2
        if innov ** 2 > gate ** 2 * s:
            rk = r2 * innov ** 2 / (gate ** 2 * s) * 10
        s = p_p[k, 0, 0] + rk
        gain = p_p[k, :, 0] / s
        x_f[k] = x_p[k] + gain * innov
        p_f[k] = p_p[k] - np.outer(gain, p_p[k, 0, :])
    x_s = x_f.copy()
    p_s = p_f.copy()
    for k in range(n - 2, -1, -1):
        dt = t[k + 1] - t[k]
        f = np.array([[1.0, dt], [0.0, 1.0]])
        c = p_f[k] @ f.T @ np.linalg.inv(p_p[k + 1])
        x_s[k] = x_f[k] + c @ (x_s[k + 1] - x_p[k + 1])
        p_s[k] = p_f[k] + c @ (p_s[k + 1] - p_p[k + 1]) @ c.T
    return x_s[:, 0], x_s[:, 1]


def smooth_measurements(feat, meas, args):
    """
    Kalman-smoothed position and velocity (Jerry sizes, depth already scaled) for every usable frame, with
    small motions removed: zero speed while Jerry stands still (gesturing, talking) and a soft deadband on
    the speed otherwise (calm_motion). Used by all variants.
    """
    n = len(feat["time_s"])
    out = {k: np.full(n, np.nan) for k in ("x", "z", "vx", "vz")}
    deadband = getattr(args, "deadband", 0.0)
    for a, b in feat["shots"]:
        vis = [i for i in range(a, b) if np.isfinite(meas["x_meas"][i])]
        if len(vis) < 2:
            continue
        z_ref = np.median(meas["z_meas"][vis])
        for run in runs(vis):
            if len(run) < 3:
                continue
            t = feat["time_s"][run]
            still = meas["still"][run]
            x, vx = rts_smooth(t, meas["x_meas"][run], args.q_x, args.r_x)
            z, vz = rts_smooth(t, meas["z_meas"][run], args.q_z, args.r_z)
            z = z_ref + args.depth_scale * (z - z_ref)
            out["x"][run], out["vx"][run] = calm_motion(t, x, vx, still, deadband)
            out["z"][run], out["vz"][run] = calm_motion(t, z, args.depth_scale * vz, still, deadband)
    return out


def zero_lag_rate_limit(values, max_step):
    """Limit the change per sample, forwards and backwards, and average: no net delay."""
    fwd, bwd = values.copy(), values.copy()
    for k in range(1, len(values)):
        fwd[k] = fwd[k - 1] + np.clip(values[k] - fwd[k - 1], -max_step, max_step)
    for k in range(len(values) - 2, -1, -1):
        bwd[k] = bwd[k + 1] + np.clip(values[k] - bwd[k + 1], -max_step, max_step)
    return (fwd + bwd) / 2


# ---------- 3. Scene planning (shared by the center and planned variants) ----------

def min_jerk(s):
    """Minimum-jerk position profile on [0, 1]: zero speed and acceleration at both ends."""
    s = np.clip(s, 0.0, 1.0)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def reach(duration, share, args):
    """Longest distance a minimum-jerk move covers in `duration` seconds within `share` of the robot's limits."""
    if duration <= 0:
        return 0.0
    v = share * args.v_max
    a = share * args.a_max
    return min(v * duration / 1.875, a * duration ** 2 / 5.774)


def plan_blocks(active, still, shot, min_gap, min_standing):
    """
    Movement blocks as (first, last, kind) frame indices of the window, where kind describes what precedes the
    block: "gap" (Jerry out of view for more than `min_gap` frames), "still" (a standing phase of at least
    `min_standing` frames) or "cut" (a cut with Jerry visible on both sides, or the very start).
    """
    n = len(active)
    long_still = np.zeros(n, dtype=bool)
    for run in runs(list(np.flatnonzero(active & still))):
        if len(run) >= min_standing:
            long_still[run] = True
    member = active & ~long_still
    blocks = []
    for j in np.flatnonzero(member):
        if blocks:
            last = blocks[-1][1]
            between = slice(last + 1, j)
            short_gap = (~active[between]).sum() <= min_gap and not long_still[between].any()
            if short_gap and shot[j] == shot[last]:
                blocks[-1][1] = j
                continue
        blocks.append([j, j])
    out = []
    prev_end = -1
    for j0, j1 in blocks:
        between = slice(prev_end + 1, j0)
        if (~active[between]).sum() > min_gap:
            kind = "gap"
        elif long_still[between].any():
            kind = "still"
        else:
            kind = "cut"
        out.append((j0, j1, kind))
        prev_end = j1
    return out


def choose_start(prev, box_lo, box_hi, preferred, max_dist):
    """
    Starting point for the next block: the preferred point if reachable, otherwise the reachable point that is
    inside the box and closest to the preferred point, otherwise as close to the box as the robot gets in time.
    """
    pref = np.clip(preferred, box_lo, box_hi)
    if np.hypot(*(pref - prev)) <= max_dist:
        return pref
    nearest = np.clip(prev, box_lo, box_hi)
    d = np.hypot(*(nearest - prev))
    if d > max_dist:
        return prev + (nearest - prev) * (max_dist / d)
    lo_l, hi_l = 0.0, 1.0  # move from `nearest` towards `pref` as far as the reach allows
    for _ in range(30):
        mid = (lo_l + hi_l) / 2
        if np.hypot(*(nearest + mid * (pref - nearest) - prev)) <= max_dist:
            lo_l = mid
        else:
            hi_l = mid
    return nearest + lo_l * (pref - nearest)


def soft_limit(u, half_range):
    """Squeeze u into (-half_range, half_range) with a tanh curve (linear near 0, flattening at the edges)."""
    return half_range * np.tanh(u / half_range)


def plan_scenes(feat, meas, win, args, strategy, start_rule):
    """
    Reference path on the stage for the center and planned variants; the two differ only in where each movement
    block starts. Shared by both:
      - blocks: a new block starts after a gap (Jerry not visible for at least --min-gap seconds), at every cut,
        and after a standing phase of at least --min-standing seconds
      - motion: within a block the robot copies Jerry's calmed Kalman velocity (no lag, acceleration limited,
        depth only as a diagonal of the sideways motion, no drift): it stands still when he stands still
      - ramps: if Jerry is already moving at a block's edge, the block borrows a ramp margin (at most a third of
        the gap next to it) so the robot can already be moving when he runs into view and brake after he leaves
    `start_rule(kind, prev, box_lo, box_hi, j0, window, ctx)` returns (target, move_time) for the block, where
    kind is "gap", "still" or "cut" and the box is where the block's whole motion fits. With strategy "planned",
    a block that needs more room than the stage has is scaled down and positions are clipped to the workspace;
    with "centre", blocks are not scaled and the whole path is squeezed into the workspace with a soft limit
    around the centre (the robot slows down near a wall instead of stopping dead).
    Returns (X, Y, k, counts).
    """
    s = smooth_measurements(feat, meas, args)
    fps = float(feat["meta"]["fps"])
    dt = 1.0 / fps
    t_win = feat["time_s"][win]
    vx = s["vx"][win]
    vz = s["vz"][win]
    active = np.isfinite(vx)
    k = speed_scale(np.nan_to_num(vx), np.zeros(len(win)), args.v_max, fill=args.fill, k_max=args.k_max)
    lo, hi = workspace(args)
    room = hi - lo
    centre = stage_centre(args)
    tan_max = np.tan(np.radians(args.max_angle))
    v_lim = 0.9 * args.v_max
    max_step = 0.8 * args.a_max * dt
    ramp = int(np.ceil(v_lim / (0.8 * args.a_max) * fps))
    X, Y = np.full(len(win), np.nan), np.full(len(win), np.nan)
    blocks = plan_blocks(active, meas["still"][win], feat["shot"][win], int(round(args.min_gap * fps)),
                         int(round(args.min_standing * fps)))
    counts = {"gap": [0, 0], "still": [0, 0], "cut": [0, 0], "scaled": 0, "blocks": len(blocks)}
    ctx = {"lo": lo, "hi": hi, "room": room, "centre": centre, "feat": feat, "win": win}
    prev = centre.copy()
    prev_j, prev_t = -1, t_win[0]
    for n_b, (j0, j1, kind) in enumerate(blocks):
        free_before = j0 - prev_j - 1
        free_after = (blocks[n_b + 1][0] if n_b + 1 < len(blocks) else len(win)) - j1 - 1
        pad0 = min(ramp, free_before // 3) if abs(k * np.nan_to_num(vx[j0])) > 0.05 else 0
        pad1 = min(ramp, free_after // 3) if abs(k * np.nan_to_num(vx[j1])) > 0.05 else 0
        a0, a1 = j0 - pad0, j1 + pad1
        VX = zero_lag_rate_limit(np.clip(k * np.nan_to_num(vx[a0:a1 + 1]), -v_lim, v_lim), max_step)
        VY = zero_lag_rate_limit(np.clip(k * np.nan_to_num(vz[a0:a1 + 1]), -v_lim, v_lim), max_step)
        VY = np.clip(VY, -tan_max * np.abs(VX), tan_max * np.abs(VX))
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
        counts[kind][0] += 1
        target, move_time = start_rule(kind, prev, box_lo, box_hi, j0, window, ctx)
        if np.hypot(*(target - prev)) > 1e-3:
            counts[kind][1] += 1
        for j in range(prev_j + 1, a0):
            f = min_jerk((t_win[j] - prev_t) / max(move_time, 1e-9))
            X[j], Y[j] = prev + (target - prev) * f
        block_xy = target + path
        if strategy == "planned":
            block_xy = np.clip(block_xy, lo, hi)
        X[a0:a1 + 1], Y[a0:a1 + 1] = block_xy[:, 0], block_xy[:, 1]
        prev = block_xy[-1]
        prev_j, prev_t = a1, t_win[a1]
    X[prev_j + 1:], Y[prev_j + 1:] = prev[0], prev[1]
    if strategy == "centre":
        half = room / 2
        X = centre[0] + soft_limit(X - centre[0], half[0])
        Y = centre[1] + soft_limit(Y - centre[1], half[1])
    return X, Y, k, counts


def window_frames(feat, args):
    """Frame indices inside --start/--end (whole clip by default)."""
    t = feat["time_s"]
    lo = args.start if args.start is not None else -np.inf
    hi = args.end if args.end is not None else np.inf
    return np.flatnonzero((t >= lo) & (t <= hi))


def speed_scale(vx, vz, v_max, fill=0.8, k_max=0.12):
    """
    Metres per Jerry size so that fast but typical movements (95th percentile of the path's speed) use `fill`
    of the robot's speed limit; capped by k_max so that a mostly static clip is not blown up.
    vz must already include the depth scale.
    """
    speed = np.hypot(vx, vz)
    speed = speed[np.isfinite(speed) & (speed > 1e-6)]
    if len(speed) == 0:
        return k_max
    return float(min(k_max, fill * v_max / np.percentile(speed, 95)))


# ---------- 4. Simulated Scout Mini ----------

def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def simulate_robot(t_ref, X_ref, Y_ref, args, dt=0.02, kp=2.5, k_theta=5.0, switch_margin=0.35,
                   deadband=0.02, slow=0.1, full_turn_speed=0.15):
    """
    A skid-steer robot following the time-indexed reference (feed-forward velocity + position feedback).
    It drives forwards or backwards, whichever needs less turning (with hysteresis), turns in place when it
    points far off, and respects the speed, acceleration, turn-rate and angular acceleration limits.
    Like a real controller it ignores position errors below `deadband` metres, does not turn for corrections
    slower than `slow` m/s (it only moves along its heading then), and turns less at low speed.
    Returns a dict of arrays at the simulation times.
    """
    t = np.arange(t_ref[0], t_ref[-1] + 1e-9, dt)
    rx = np.interp(t, t_ref, X_ref)
    ry = np.interp(t, t_ref, Y_ref)
    vx_ff = np.gradient(rx, t)
    vy_ff = np.gradient(ry, t)
    n = len(t)
    px, py, th = np.empty(n), np.empty(n), np.empty(n)
    v_out, w_out = np.zeros(n), np.zeros(n)
    px[0], py[0], th[0] = rx[0], ry[0], 0.0
    v = w = 0.0
    direction = 1.0
    for k in range(1, n):
        ex, ey = rx[k - 1] - px[k - 1], ry[k - 1] - py[k - 1]
        e = np.hypot(ex, ey)
        if e > 0:
            shrink = max(0.0, e - deadband) / e
            ex, ey = ex * shrink, ey * shrink
        dx = vx_ff[k - 1] + kp * ex
        dy = vy_ff[k - 1] + kp * ey
        speed = np.hypot(dx, dy)
        if speed < slow:
            # Small correction: move along the current heading only, no turning
            v_cmd = dx * np.cos(th[k - 1]) + dy * np.sin(th[k - 1])
            w_cmd = 0.0
        else:
            ang = np.arctan2(dy, dx)
            err_f = wrap(ang - th[k - 1])
            err_b = wrap(ang + np.pi - th[k - 1])
            err_cur = err_f if direction > 0 else err_b
            err_other = err_b if direction > 0 else err_f
            if abs(err_other) + switch_margin < abs(err_cur):
                direction = -direction
                err_cur = err_other
            w_cmd = np.clip(k_theta * err_cur, -args.w_max, args.w_max) * min(1.0, speed / full_turn_speed)
            align = np.cos(err_cur) if abs(err_cur) < np.radians(70) else 0.0
            v_cmd = direction * min(speed * align, args.v_max)
        v += np.clip(v_cmd - v, -args.a_max * dt, args.a_max * dt)
        w += np.clip(w_cmd - w, -args.alpha_max * dt, args.alpha_max * dt)
        th[k] = wrap(th[k - 1] + w * dt)
        px[k] = px[k - 1] + v * np.cos(th[k - 1]) * dt
        py[k] = py[k - 1] + v * np.sin(th[k - 1]) * dt
        v_out[k], w_out[k] = v, w
    return {"t": t, "x": px, "y": py, "theta": th, "v": v_out, "w": w_out, "ref_x": rx, "ref_y": ry}


# ---------- 5. Scoring ----------

def evaluate(feat, meas, win, ref_X, ref_Y, sim, args, move_threshold=1.0):
    """Scores for one variant over the window frames."""
    t_win = feat["time_s"][win]
    rob_x = np.interp(t_win, sim["t"], sim["x"])
    rob_y = np.interp(t_win, sim["t"], sim["y"])
    err = np.hypot(rob_x - ref_X, rob_y - ref_Y)
    rob_vx = np.interp(t_win, sim["t"], np.gradient(sim["x"], sim["t"]))
    vx_ref = meas["vx_ref"][win]
    valid = np.isfinite(vx_ref)
    moving = valid & (np.abs(vx_ref) > move_threshold)
    agree = np.sign(rob_vx[moving]) == np.sign(vx_ref[moving])
    agree &= np.abs(rob_vx[moving]) > 0.02  # standing still while Jerry runs does not count as agreement

    def corr(a, b):
        if len(a) < 3 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
            return float("nan")
        return float(np.corrcoef(a, b)[0, 1])

    a_series = np.where(valid, vx_ref, 0.0)
    best_lag, best_c = 0, -np.inf
    max_lag = int(round(feat["meta"]["fps"]))
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            c = corr(a_series[:len(a_series) - lag], rob_vx[lag:])
        else:
            c = corr(a_series[-lag:], rob_vx[:lag])
        if np.isfinite(c) and c > best_c:
            best_lag, best_c = lag, c
    lo, hi = workspace(args)
    outside = ((sim["x"] < lo[0] - 0.02) | (sim["x"] > hi[0] + 0.02) |
               (sim["y"] < lo[1] - 0.02) | (sim["y"] > hi[1] + 0.02))
    rotating = (np.abs(sim["v"]) < 0.05) & (np.abs(sim["w"]) > 0.3)
    s = np.sign(np.where(np.abs(rob_vx) > 0.05, rob_vx, 0.0))
    s = s[s != 0]
    reversals = int(np.sum(s[1:] != s[:-1])) if len(s) > 1 else 0
    duration = t_win[-1] - t_win[0]
    # Robot speed while Jerry barely moves (independent of the standing-still detection)
    jerry_still = valid & (np.abs(vx_ref) < 0.5)
    still_speed = float(np.mean(np.abs(rob_vx[jerry_still])) * 100) if jerry_still.any() else float("nan")
    # How much of the usable stage width is visited, and time spent within 10 cm of a side limit
    width_used = float(np.ptp(sim["x"]) / (hi[0] - lo[0]) * 100)
    at_wall = float(np.mean((sim["x"] < lo[0] + 0.1) | (sim["x"] > hi[0] - 0.1)) * 100)
    return {
        "tracking_error_rms_cm": round(float(np.sqrt(np.mean(err ** 2)) * 100), 1),
        "direction_agreement_pct": round(float(agree.mean() * 100), 1) if moving.any() else float("nan"),
        "lateral_velocity_corr": round(corr(vx_ref[valid], rob_vx[valid]), 3),
        "lag_s": round(best_lag / feat["meta"]["fps"], 3),
        "robot_speed_jerry_still_cms": round(still_speed, 1),
        "robot_max_speed_ms": round(float(np.max(np.abs(sim["v"]))), 2),
        "lateral_reversals_per_min": round(reversals / max(duration, 1e-6) * 60, 1),
        "turning_in_place_pct": round(float(rotating.mean() * 100), 1),
        "outside_workspace_pct": round(float(outside.mean() * 100), 2),
        "stage_width_used_pct": round(width_used, 1),
        "at_side_wall_pct": round(at_wall, 1),
    }


SCORE_HELP = {
    "tracking_error_rms_cm": "how far the simulated robot is from the reference (lower = feasible)",
    "direction_agreement_pct": "frames where Jerry moves sideways and the robot moves the same way (higher = better)",
    "lateral_velocity_corr": "correlation of Jerry's and the robot's sideways velocity (1 = perfect)",
    "lag_s": "delay of the robot behind Jerry (0 = in sync)",
    "robot_speed_jerry_still_cms": "average sideways speed of the robot while Jerry barely moves (lower = calmer)",
    "lateral_reversals_per_min": "left/right direction changes of the robot per minute (lower = calmer)",
    "turning_in_place_pct": "time the robot spends turning on the spot",
    "stage_width_used_pct": "share of the usable stage width the robot visits (higher = more of the stage used)",
    "at_side_wall_pct": "time the robot spends within 10 cm of a side limit (lower = more room to move)",
}


# ---------- Output ----------

def write_outputs(out_dir, name, feat, meas, win, result, sim, scores, args):
    out_dir.mkdir(parents=True, exist_ok=True)
    t_win = feat["time_s"][win]
    with open(out_dir / f"path_{args.mode}.csv", "w") as f:
        f.write("frame,time_s,shot,visible,ref_x_m,ref_y_m,robot_x_m,robot_y_m,robot_heading_rad\n")
        rob = {k: np.interp(t_win, sim["t"], sim[k]) for k in ("x", "y")}
        heading = np.interp(t_win, sim["t"], np.unwrap(sim["theta"]))
        for j, i in enumerate(win):
            f.write(f"{i},{t_win[j]:.3f},{feat['shot'][i]},{int(feat['visible'][i])},{result['X'][j]:.3f},"
                    f"{result['Y'][j]:.3f},{rob['x'][j]:.3f},{rob['y'][j]:.3f},{wrap(heading[j]):.3f}\n")
    with open(out_dir / f"robot_{args.mode}.csv", "w") as f:
        # Robot trajectory at 25 Hz: what a Scout Mini would actually drive
        f.write("time_s,x_m,y_m,heading_rad,v_ms,w_rads\n")
        for k in range(0, len(sim["t"]), 2):
            f.write(f"{sim['t'][k]:.3f},{sim['x'][k]:.3f},{sim['y'][k]:.3f},{sim['theta'][k]:.3f},"
                    f"{sim['v'][k]:.3f},{sim['w'][k]:.3f}\n")
    (out_dir / f"scores_{args.mode}.json").write_text(json.dumps({"variant": name, **scores}, indent=1))


def print_scores(name, scores):
    print(f"Scores for {name}:")
    for k, v in scores.items():
        print(f"  {k:28s} {v}")


# ---------- Video ----------

class StageView:
    """Draws the stage, the reference and the simulated robot into a square panel."""

    def __init__(self, args, size):
        self.args, self.size = args, size
        self.width, self.depth = stage_size(args)
        margin = int(size * 0.09)
        self.scale = min((size - 2 * margin) / self.width, (size - 2 * margin) / self.depth)
        self.ox = (size - self.width * self.scale) / 2  # left edge of the stage in the panel
        self.oy = (size - self.depth * self.scale) / 2  # distance of the stage from the top and bottom
        self.lo, self.hi = workspace(args)

    def px(self, x, y):
        return (int(round(self.ox + x * self.scale)), int(round(self.size - self.oy - y * self.scale)))

    def draw(self, title, t_now, t_win, ref_X, ref_Y, j, sim, trail_s):
        s = self.size
        img = np.full((s, s, 3), 30, np.uint8)
        font = cv2.FONT_HERSHEY_SIMPLEX
        fs = s / 900
        for g in np.arange(0, self.width + 1e-6, 0.5):
            cv2.line(img, self.px(g, 0), self.px(g, self.depth), (50, 50, 50), 1)
        for g in np.arange(0, self.depth + 1e-6, 0.5):
            cv2.line(img, self.px(0, g), self.px(self.width, g), (50, 50, 50), 1)
        cv2.rectangle(img, self.px(0, self.depth), self.px(self.width, 0), (160, 160, 160), 2)
        cv2.rectangle(img, self.px(self.lo[0], self.hi[1]), self.px(self.hi[0], self.lo[1]), (70, 70, 100), 1)
        top = self.px(0, self.depth)[1]
        bottom = self.px(0, 0)[1]
        cv2.putText(img, "screen", (s // 2 - int(30 * fs * 2), top - 8), font, fs * 1.2, (170, 170, 170), 1)
        cv2.putText(img, "audience", (s // 2 - int(38 * fs * 2), bottom + int(24 * fs * 2)), font,
                    fs * 1.2, (170, 170, 170), 1)
        cv2.putText(img, f"{self.width:g} x {self.depth:g} m", (s - int(150 * fs * 2), int(22 * fs * 2)), font,
                    fs * 1.1, (150, 150, 150), 1)
        cv2.putText(img, title, (8, int(22 * fs * 2)), font, fs * 1.3, (235, 235, 235), 1)
        # Reference (orange) and robot (green) trails
        lo_t = t_now - trail_s
        sel = np.flatnonzero((t_win >= lo_t) & (t_win <= t_now))
        if len(sel) > 1:
            pts = np.array([self.px(ref_X[k], ref_Y[k]) for k in sel], np.int32)
            cv2.polylines(img, [pts], False, TRAIL_COLOR, 2, cv2.LINE_AA)
        ks = np.flatnonzero((sim["t"] >= lo_t) & (sim["t"] <= t_now))[::3]
        if len(ks) > 1:
            pts = np.array([self.px(sim["x"][k], sim["y"][k]) for k in ks], np.int32)
            cv2.polylines(img, [pts], False, ROBOT_COLOR, 1, cv2.LINE_AA)
        # Robot body
        k = int(np.clip(np.searchsorted(sim["t"], t_now), 0, len(sim["t"]) - 1))
        x, y, th = sim["x"][k], sim["y"][k], sim["theta"][k]
        c, sn = np.cos(th), np.sin(th)
        corners = []
        for dl, dw in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
            cx = x + dl * ROBOT_LENGTH / 2 * c - dw * ROBOT_WIDTH / 2 * sn
            cy = y + dl * ROBOT_LENGTH / 2 * sn + dw * ROBOT_WIDTH / 2 * c
            corners.append(self.px(cx, cy))
        overlay = img.copy()
        cv2.fillPoly(overlay, [np.array(corners, np.int32)], (40, 90, 40))
        img = cv2.addWeighted(overlay, 0.6, img, 0.4, 0)
        cv2.polylines(img, [np.array(corners, np.int32)], True, ROBOT_COLOR, 2, cv2.LINE_AA)
        cv2.line(img, self.px(x, y), self.px(x + ROBOT_LENGTH / 2 * c, y + ROBOT_LENGTH / 2 * sn), ROBOT_COLOR, 2,
                 cv2.LINE_AA)
        cv2.circle(img, self.px(ref_X[j], ref_Y[j]), max(3, int(6 * fs * 2)), TRAIL_COLOR, -1, cv2.LINE_AA)
        cv2.putText(img, f"{abs(sim['v'][k]):.2f} m/s", (8, s - 10), font, fs * 1.1, (200, 200, 200), 1)
        return img


def clip_frame(inp, feat, i, masks_cache, slip=False, still=False):
    """
    Frame i with Jerry's mask (red with a label if the mask was discarded as a tracking slip), shot, time and
    a "standing still" label while Jerry counts as standing.
    """
    inp = Path(inp)
    sid = int(feat["shot"][i])
    if sid not in masks_cache:
        masks_cache.clear()
        masks_cache[sid] = load_shot_masks(inp, sid)
    masks = masks_cache[sid]
    frame = cv2.imread(str(Path(inp) / "frames" / feat["frame_names"][i]))
    a = feat["shots"][sid][0]
    if masks is not None and masks[i - a].any():
        overlay = frame.copy()
        overlay[masks[i - a]] = (40, 40, 230) if slip else MASK_COLOR
        frame = cv2.addWeighted(overlay, 0.5, frame, 0.5, 0)
        if slip:
            cv2.putText(frame, "ignored: probably not Jerry", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 230), 2)
    h, w = frame.shape[:2]
    cv2.putText(frame, f"shot {sid}  t={feat['time_s'][i]:.1f}s", (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1)
    if still and not slip:
        cv2.putText(frame, "standing still", (w - 150, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 230, 120), 2)
    return frame


def open_writer(path, width, height, fps):
    return subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
         "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
        stdin=subprocess.PIPE,
    )


def render_variant_video(path, inp, feat, meas, win, result, sim, title, args):
    h, w = feat["hw"]
    view = StageView(args, int(h))
    ff = open_writer(path, int(w + h), int(h), feat["meta"]["fps"])
    t_win = feat["time_s"][win]
    masks_cache = {}
    for j, i in enumerate(win):
        panel = view.draw(title, t_win[j], t_win, result["X"], result["Y"], j, sim, args.trail)
        frame = clip_frame(inp, feat, i, masks_cache, bool(meas["slip"][i]), bool(meas["still"][i]))
        ff.stdin.write(np.hstack([frame, panel]).tobytes())
    ff.stdin.close()
    assert ff.wait() == 0, "ffmpeg encoding failed"


# ---------- Running one variant ----------

def run_variant(name, title, compute, args):
    """Load, compute the variant's reference, simulate the robot, score and write everything."""
    inp = Path(args.inp)
    feat = load_features(inp, args.mode)
    meas = measure(feat, args)
    win = window_frames(feat, args)
    if len(win) < 2:
        raise SystemExit("No frames in the selected time range")
    n_slip = int((meas["slip"][win] & feat["visible"][win]).sum())
    n_vis = int(feat["visible"][win].sum())
    print(f"Tracking slips ignored: {n_slip} of {n_vis} frames with a mask")
    result = compute(feat, meas, win, args)
    sim = simulate_robot(feat["time_s"][win], result["X"], result["Y"], args)
    scores = evaluate(feat, meas, win, result["X"], result["Y"], sim, args)
    out_dir = inp / "floor_variants" / name
    write_outputs(out_dir, name, feat, meas, win, result, sim, scores, args)
    print_scores(name, scores)
    if not args.no_video:
        video = out_dir / f"floor_{args.mode}.mp4"
        print("Rendering video ...")
        render_variant_video(video, inp, feat, meas, win, result, sim, title, args)
        print(f"Wrote {video}")
    print(f"Outputs in {out_dir}")
    return feat, meas, win, result, sim, scores
