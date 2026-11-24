"""
Task 2: Jerry's floor path, reconstructed from the Task 1 tracking output, without noise zigzags and
smooth enough for a robot to follow.

Input: an output folder of track_full.py (frames/, masks/, shots.json, meta.json).
Output, written into the same folder:
  jerry_floor_<mode>.csv   per frame: time_s, shot, visible, x, z (cleaned), x_raw, z_raw, key (1 = key point)
                           x = lateral (+ = right), z = distance to the camera, both in Jerry sizes
  floor_<mode>.mp4         side-by-side video: clip with mask and trail | top-down view with the recent
                           cleaned path (--trail seconds) and Jerry's current position

Model (pinhole camera; unit = Jerry's apparent size, so close-ups and wide shots are comparable):
  s = sqrt(mask area)     Jerry's size on screen in pixels
  z = focal / s           distance to the camera: bigger on screen = closer
  x                       starts at (u - W/2) / s at Jerry's first appearance in a shot and is then
                          integrated from frame-to-frame steps (du + camera pan) / s, so that a long pan
                          does not amplify the noise of s
Modes:
  world   camera motion is estimated from the background (ORB features + RANSAC, Jerry masked out)
          and added to Jerry's screen motion, so running during a pan shows up as running
  screen  camera motion is ignored: Jerry's position as seen on screen (baseline)
Each shot is reconstructed on its own (the viewpoint jumps at a cut) and starts at Jerry's screen position.

Cleaning:
  1. Robust depth   the mask size also changes when Jerry is partly hidden, squashed or holding
                    something; size outliers are replaced by the local median, the depth may only change
                    at a limited rate, and its amplitude is scaled down (lateral motion dominates)
  2. Simplify       Ramer-Douglas-Peucker on (x, z, time): wiggles smaller than --simplify Jerry sizes
                    are removed, while real direction changes (left, right, left again) are kept.
                    Time is part of the distance, so a pause before a dash keeps its own key point
                    and the timing stays in sync with the clip
  3. Smooth curve   shape-preserving cubic interpolation (PCHIP) through the key points, evaluated at
                    every frame: soft turns, no overshoot, and pauses stay pauses

Usage (from the project root):
  python tracking/floor_path.py                     # world mode on outputs/full
  python tracking/floor_path.py --mode screen       # baseline without camera compensation
  python tracking/floor_path.py --simplify 1.5 --depth-scale 0.3
"""
import argparse
import csv
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

MASK_COLOR = (255, 144, 30)  # same blue as track_full.py (BGR)
TRAIL_COLOR = (0, 165, 255)
DOT_COLOR = (80, 220, 80)

ORB = cv2.ORB_create(nfeatures=1500)
MATCHER = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)


# ---------- Helpers ----------

def parse_time(s):
    """'hh:mm:ss', 'mm:ss' or seconds -> seconds (None -> 0)."""
    return sum(float(v) * 60 ** i for i, v in enumerate(reversed(s.split(":")))) if s else 0.0


def load_shot_masks(inp, sid):
    """Masks of one shot as a bool array (frames, h, w), or None if the shot was not tracked."""
    path = inp / "masks" / f"shot_{sid:03d}.npz"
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
    Returns (cam_x, cam_y, counts of the estimation methods).
    """
    n = b - a
    dx, dy = np.zeros(n), np.zeros(n)
    ok = np.ones(n, dtype=bool)
    methods = {"orb": 0, "phase": 0, "none": 0}
    prev = grey(a)
    empty = np.zeros(prev.shape, dtype=bool)
    for k in range(1, n):
        cur = grey(a + k)
        m0 = masks[k - 1] if masks is not None else empty
        m1 = masks[k] if masks is not None else empty
        dx[k], dy[k], how = estimate_shift(prev, cur, m0, m1)
        methods[how] += 1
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
    return -np.cumsum(dx), -np.cumsum(dy), methods


# ---------- 1. Robust depth ----------

def robust_depth(size, frames, fps, focal, outlier_ratio, depth_rate, sigma):
    """
    Distance to the camera (in Jerry sizes) for the visible frames of one shot.
    size: mask sizes at those frames; frames: their frame indices (gaps allowed).
    Returns (z, size_clean) with size_clean = focal / z, used for the lateral scale.
    """
    log_size = np.log(size)
    window = max(5, int(fps) | 1)  # about one second, odd
    local = median_filter(log_size, window)
    outliers = np.abs(log_size - local) > np.log(outlier_ratio)
    log_size[outliers] = local[outliers]
    z = focal / np.exp(log_size)
    # Limit how fast the depth can change, in both directions, then average (no lag either way)
    steps = np.diff(frames) / fps * depth_rate
    fwd, bwd = z.copy(), z.copy()
    for k in range(1, len(z)):
        fwd[k] = fwd[k - 1] + np.clip(z[k] - fwd[k - 1], -steps[k - 1], steps[k - 1])
    for k in range(len(z) - 2, -1, -1):
        bwd[k] = bwd[k + 1] + np.clip(z[k] - bwd[k + 1], -steps[k], steps[k])
    z = gaussian_smooth((fwd + bwd) / 2, sigma)
    return z, focal / z


# ---------- 2. Simplification ----------

def point_segment_distance(p, a, b):
    ab = b - a
    denom = ab @ ab
    t = 0.0 if denom == 0 else np.clip((p - a) @ ab / denom, 0.0, 1.0)
    return np.linalg.norm(p - (a + t * ab))


def simplify(points, epsilon):
    """Ramer-Douglas-Peucker: indices of the points that keep the polyline within `epsilon`."""
    n = len(points)
    if n <= 2:
        return list(range(n))
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        s, e = stack.pop()
        if e - s < 2:
            continue
        dists = [point_segment_distance(points[k], points[s], points[e]) for k in range(s + 1, e)]
        k = int(np.argmax(dists))
        if dists[k] > epsilon:
            k += s + 1
            keep[k] = True
            stack += [(s, k), (k, e)]
    return list(np.flatnonzero(keep))


# ---------- 3. Smooth curve ----------

def pchip(t_key, y_key, t):
    """Shape-preserving cubic Hermite interpolation (Fritsch-Carlson), evaluated at times t."""
    t_key, y_key = np.asarray(t_key, float), np.asarray(y_key, float)
    if len(t_key) == 1:
        return np.full(len(t), y_key[0])
    h = np.diff(t_key)
    delta = np.diff(y_key) / h
    d = np.zeros(len(t_key))
    if len(t_key) == 2:
        d[:] = delta[0]
    else:
        for k in range(1, len(t_key) - 1):
            if delta[k - 1] * delta[k] > 0:  # same direction: weighted harmonic mean, else a flat tangent
                w1, w2 = 2 * h[k] + h[k - 1], h[k] + 2 * h[k - 1]
                d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k])
        for k, (dk, dn, hk, hn) in ((0, (delta[0], delta[1], h[0], h[1])),
                                    (-1, (delta[-1], delta[-2], h[-1], h[-2]))):
            end = ((2 * hk + hn) * dk - hk * dn) / (hk + hn)
            if np.sign(end) != np.sign(dk):
                end = 0.0
            elif np.sign(dk) != np.sign(dn) and abs(end) > abs(3 * dk):
                end = 3 * dk
            d[k] = end
    idx = np.clip(np.searchsorted(t_key, t, side="right") - 1, 0, len(t_key) - 2)
    s = (t - t_key[idx]) / h[idx]
    h00, h10 = 2 * s ** 3 - 3 * s ** 2 + 1, s ** 3 - 2 * s ** 2 + s
    h01, h11 = -2 * s ** 3 + 3 * s ** 2, s ** 3 - s ** 2
    return h00 * y_key[idx] + h10 * h[idx] * d[idx] + h01 * y_key[idx + 1] + h11 * h[idx] * d[idx + 1]


# ---------- Pipeline ----------

def reconstruct(inp, mode, args):
    meta = json.loads((inp / "meta.json").read_text())
    shots = json.loads((inp / "shots.json").read_text())["shots"]
    fps = meta["fps"]
    frame_names = sorted(f.name for f in (inp / "frames").glob("*.jpg"))
    n = len(frame_names)
    h, w = cv2.imread(str(inp / "frames" / frame_names[0])).shape[:2]
    focal = args.focal or w
    nan = np.full(n, np.nan)
    data = {k: nan.copy() for k in ("u", "v", "size", "cam_x", "cam_y", "x", "z", "x_raw", "z_raw")}
    data["visible"] = np.zeros(n, dtype=bool)
    data["key"] = np.zeros(n, dtype=bool)
    data["shot"] = np.zeros(n, dtype=int)
    data["time_s"] = parse_time(meta["start"]) + np.arange(n) / fps

    def grey(i):
        return cv2.cvtColor(cv2.imread(str(inp / "frames" / frame_names[i])), cv2.COLOR_BGR2GRAY)

    for sid, (a, b) in enumerate(shots):
        data["shot"][a:b] = sid
        masks = load_shot_masks(inp, sid)
        if masks is None:
            continue
        for i in range(a, b):
            m = masks[i - a]
            if m.any():
                ys, xs = np.nonzero(m)
                data["u"][i], data["v"][i] = xs.mean(), ys.mean()
                data["size"][i] = np.sqrt(len(xs))
                data["visible"][i] = True
        if mode == "world":
            data["cam_x"][a:b], data["cam_y"][a:b], _ = estimate_camera(grey, a, b, masks)
        else:
            data["cam_x"][a:b] = data["cam_y"][a:b] = 0.0
        vis = [i for i in range(a, b) if data["visible"][i]]
        if len(vis) < 2:
            continue
        vis_arr = np.array(vis)

        # Raw path without any cleaning (kept in the CSV for comparison)
        raw_size = data["size"][vis]
        world_u = data["u"][vis] + data["cam_x"][vis]
        x_raw = np.empty(len(vis))
        x_raw[0] = (data["u"][vis[0]] - w / 2) / raw_size[0]
        for k in range(1, len(vis)):
            x_raw[k] = x_raw[k - 1] + (world_u[k] - world_u[k - 1]) / ((raw_size[k] + raw_size[k - 1]) / 2)
        data["x_raw"][vis] = x_raw
        data["z_raw"][vis] = focal / raw_size

        # 1. Robust depth, and the lateral position scaled with the cleaned size
        z, size = robust_depth(raw_size.copy(), vis_arr, fps, focal, args.outlier_ratio, args.depth_rate,
                               args.smooth * fps)
        x = np.empty(len(vis))
        x[0] = (data["u"][vis[0]] - w / 2) / size[0]
        for k in range(1, len(vis)):
            x[k] = x[k - 1] + (world_u[k] - world_u[k - 1]) / ((size[k] + size[k - 1]) / 2)
        z_ref = np.median(z)
        z = z_ref + args.depth_scale * (z - z_ref)

        # 2. + 3. Per run of consecutive frames: simplify, then a smooth curve through the key points
        pos = 0
        n_keys = 0
        for run in runs(vis):
            sl = slice(pos, pos + len(run))
            pos += len(run)
            xr = gaussian_smooth(x[sl], args.smooth * fps)
            zr = z[sl]
            t = data["time_s"][run]
            pts = np.column_stack([xr, zr, (t - t[0]) * args.time_weight])
            keys = simplify(pts, args.simplify)
            n_keys += len(keys)
            data["x"][run] = pchip(t[keys], xr[keys], t)
            data["z"][run] = pchip(t[keys], zr[keys], t)
            data["key"][np.array(run)[keys]] = True

        xs, zs = data["x"][vis], data["z"][vis]
        print(f"  shot {sid}: {len(vis)}/{b - a} frames visible, {n_keys} key points, "
              f"x {xs.min():.1f}..{xs.max():.1f}, z {zs.min():.1f}..{zs.max():.1f}")
    return meta, shots, frame_names, (h, w), data


def write_csv(path, data):
    cols = ["time_s", "shot", "visible", "x", "z", "x_raw", "z_raw", "key"]
    with open(path, "w", newline="") as f:
        cw = csv.writer(f)
        cw.writerow(["frame"] + cols)
        for i in range(len(data["time_s"])):
            row = [i]
            for c in cols:
                val = data[c][i]
                if c in ("shot", "visible", "key"):
                    row.append(int(val))
                elif np.isnan(val):
                    row.append("")
                else:
                    row.append(round(float(val), 3) + 0.0)  # + 0.0 turns -0.0 into 0.0
            cw.writerow(row)


# ---------- Video ----------

def nice_step(extent):
    """Grid spacing giving roughly 4-8 lines over `extent`."""
    for step in (0.5, 1, 2, 5, 10, 20, 50, 100):
        if extent / step <= 8:
            return step
    return 200


def shot_view(data, a, b, panel, margin=40, min_extent=6.0):
    """Mapping from floor coordinates (x, z) to panel pixels for one shot (equal aspect, far = top)."""
    x = data["x"][a:b]
    z = data["z"][a:b]
    ok = ~np.isnan(x)
    if not ok.any():
        return None
    x0, x1 = x[ok].min(), x[ok].max()
    z0, z1 = z[ok].min(), z[ok].max()
    extent = max(x1 - x0, z1 - z0, min_extent)
    scale = (panel - 2 * margin) / extent
    cx, cz = (x0 + x1) / 2, (z0 + z1) / 2

    def to_px(xv, zv):
        return int(round(panel / 2 + (xv - cx) * scale)), int(round(panel / 2 - (zv - cz) * scale))
    return to_px, (cx, cz, extent)


def draw_panel(data, i, a, b, view, panel, trail_n, mode, sid):
    img = np.full((panel, panel, 3), 32, np.uint8)
    cv2.putText(img, f"top-down ({mode})  shot {sid}", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)
    cv2.putText(img, "far", (panel - 40, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
    cv2.putText(img, "camera", (panel // 2 - 28, panel - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
    if view is None:
        cv2.putText(img, "Jerry not tracked in this shot", (40, panel // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (150, 150, 150), 1)
        return img
    to_px, (cx, cz, extent) = view
    step = nice_step(extent)
    half = extent / 2 + step
    for gx in np.arange(np.floor((cx - half) / step) * step, cx + half, step):
        px = to_px(gx, cz)[0]
        cv2.line(img, (px, 30), (px, panel - 25), (55, 55, 55), 1)
    for gz in np.arange(np.floor((cz - half) / step) * step, cz + half, step):
        pz = to_px(cx, gz)[1]
        cv2.line(img, (0, pz), (panel, pz), (55, 55, 55), 1)
    cv2.putText(img, f"grid: {step:g} Jerry sizes", (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)

    # Only the recent part of the cleaned path (trail) and Jerry's current position
    for run in runs([j for j in range(max(a, i - trail_n), i + 1) if data["visible"][j]]):
        pts = np.array([to_px(data["x"][j], data["z"][j]) for j in run], np.int32)
        if len(pts) > 1:
            cv2.polylines(img, [pts], False, TRAIL_COLOR, 2, cv2.LINE_AA)
    last = next((j for j in range(i, a - 1, -1) if data["visible"][j]), None)
    if last is not None:
        p = to_px(data["x"][last], data["z"][last])
        if last == i:
            cv2.circle(img, p, 7, DOT_COLOR, -1, cv2.LINE_AA)
        else:
            cv2.circle(img, p, 7, DOT_COLOR, 1, cv2.LINE_AA)
            cv2.putText(img, "not visible", (p[0] + 10, p[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.4, DOT_COLOR, 1)
    return img


def render_video(inp, out_path, shots, frame_names, hw, data, mode, trail_s, fps):
    h, w = hw
    panel = h
    trail_n = max(1, int(trail_s * fps))
    ff = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w + panel}x{h}",
         "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
         str(out_path)],
        stdin=subprocess.PIPE,
    )
    for sid, (a, b) in enumerate(shots):
        masks = load_shot_masks(inp, sid)
        view = shot_view(data, a, b, panel) if masks is not None else None
        for i in range(a, b):
            frame = cv2.imread(str(inp / "frames" / frame_names[i]))
            if masks is not None and masks[i - a].any():
                overlay = frame.copy()
                overlay[masks[i - a]] = MASK_COLOR
                frame = cv2.addWeighted(overlay, 0.5, frame, 0.5, 0)
            if masks is not None:
                # Trail of Jerry's raw centroid, drawn where those points are now (moves with the background
                # in world mode)
                for run in runs([j for j in range(max(a, i - trail_n), i + 1) if data["visible"][j]]):
                    pts = np.array([(data["u"][j] + data["cam_x"][j] - data["cam_x"][i],
                                     data["v"][j] + data["cam_y"][j] - data["cam_y"][i]) for j in run], np.int32)
                    if len(pts) > 1:
                        cv2.polylines(frame, [pts], False, TRAIL_COLOR, 2, cv2.LINE_AA)
            cv2.putText(frame, f"shot {sid}  t={data['time_s'][i]:.1f}s", (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (255, 255, 255), 1)
            out = np.hstack([frame, draw_panel(data, i, a, b, view, panel, trail_n, mode, sid)])
            ff.stdin.write(out.tobytes())
    ff.stdin.close()
    assert ff.wait() == 0, "ffmpeg encoding failed"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", default=str(ROOT / "outputs" / "full"), help="output folder of track_full.py")
    p.add_argument("--mode", default="world", choices=["world", "screen"],
                   help="world: compensate camera motion (default); screen: Jerry as seen on screen (baseline)")
    p.add_argument("--focal", type=float, default=None, help="focal length in pixels (default: frame width)")
    p.add_argument("--simplify", type=float, default=1.0,
                   help="remove wiggles smaller than this many Jerry sizes (higher = calmer path)")
    p.add_argument("--time-weight", type=float, default=4.0,
                   help="Jerry sizes per second of timing error in the simplification "
                        "(higher = timing kept more exactly, fewer pauses merged into movements)")
    p.add_argument("--depth-scale", type=float, default=0.5, help="scale of depth changes (1 = as measured)")
    p.add_argument("--depth-rate", type=float, default=6.0, help="max depth change in Jerry sizes per second")
    p.add_argument("--outlier-ratio", type=float, default=1.35,
                   help="mask sizes off by more than this factor from the local median count as outliers")
    p.add_argument("--smooth", type=float, default=0.1, help="light smoothing (Gaussian sigma) in seconds")
    p.add_argument("--trail", type=float, default=2.0, help="trail length in the video, in seconds")
    p.add_argument("--no-video", action="store_true", help="skip the side-by-side video")
    args = p.parse_args()

    inp = Path(args.inp)
    print(f"Reconstructing floor path ({args.mode} mode) from {inp}")
    meta, shots, frame_names, hw, data = reconstruct(inp, args.mode, args)
    csv_path = inp / f"jerry_floor_{args.mode}.csv"
    write_csv(csv_path, data)
    print(f"Wrote {csv_path}")
    if not args.no_video:
        video_path = inp / f"floor_{args.mode}.mp4"
        print("Rendering side-by-side video ...")
        render_video(inp, video_path, shots, frame_names, hw, data, args.mode, args.trail, meta["fps"])
        print(f"Wrote {video_path}")


if __name__ == "__main__":
    main()
