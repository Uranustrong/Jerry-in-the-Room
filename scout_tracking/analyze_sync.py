"""Analyze playback and SCOUT synchronization logs and render a diagnostic plot."""

import argparse
import csv
from dataclasses import dataclass
import math
from pathlib import Path
from statistics import median
import sys


VIDEO_COLUMNS = {"session", "seq", "video_time_s", "video_state", "send_unix_ns"}
SCOUT_COLUMNS = {
    "session", "seq", "video_state", "decision_unix_ns", "poll_unix_ns", "event", "published",
    "command_v_m_s", "command_w_rad_s", "odom_v_m_s", "odom_w_rad_s", "odom_stamp_ros_ns",
}


def read_log(path, columns):
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        missing = columns.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")
        rows = list(reader)
    if any(row[name] is None for row in rows for name in columns):
        raise ValueError(f"{path}: incomplete CSV row")
    return rows


def velocity(row, prefix):
    linear, angular = (row[f"{prefix}_{axis}"] for axis in ("v_m_s", "w_rad_s"))
    if not linear or not angular:
        return None
    values = float(linear), float(angular)
    return values if all(map(math.isfinite, values)) else None


def moving(values, thresholds):
    if values is None:
        return None
    return any(abs(speed) > threshold for speed, threshold in zip(values, thresholds))


def milliseconds(end_ns, start_ns):
    if end_ns is not None:
        return (end_ns - start_ns) / 1e6
    return None


@dataclass(frozen=True)
class Response:
    kind: str
    send_ns: int
    video_s: float
    decision_ns: int | None
    motion_ns: int | None
    motion_status: str


def reaction(sample, decisions, thresholds):
    paused = sample["video_state"] == "paused"
    kind = "pause" if paused else "resume"
    expected_event = "paused" if paused else "tracking"
    command = next((row for row in decisions if row["event"] == expected_event
                    and (not paused or velocity(row, "command") == (0.0, 0.0))), None)
    send_ns = int(sample["send_unix_ns"])
    position = float(sample["video_time_s"])

    if command is None:
        return Response(kind, send_ns, position, None, None, "controller event absent")

    decision_ns = int(command["decision_unix_ns"])
    if command["published"] != "1":
        return Response(kind, send_ns, position, decision_ns, None, "dry run")

    # The odometry cached when the first command is generated is the baseline.
    baseline = moving(velocity(command, "odom"), thresholds)
    if baseline is None or not command["odom_stamp_ros_ns"]:
        return Response(kind, send_ns, position, decision_ns, None, "odometry baseline absent")
    if baseline == (not paused):
        status = "already stopped" if paused else "already moving"
        return Response(kind, send_ns, position, decision_ns, None, status)

    last_stamp = int(command["odom_stamp_ros_ns"])
    for row in decisions:
        observed_ns = int(row["decision_unix_ns"])
        if observed_ns <= decision_ns or row["event"] != expected_event or not row["odom_stamp_ros_ns"]:
            continue
        stamp = int(row["odom_stamp_ros_ns"])
        if stamp <= last_stamp:
            continue
        last_stamp = stamp
        motion = moving(velocity(row, "odom"), thresholds)
        if motion is not None and motion == (not paused):
            return Response(kind, send_ns, position, decision_ns, observed_ns, "observed")
    return Response(kind, send_ns, position, decision_ns, None, "threshold not reached in this state")


def analyze(video, scout, session, thresholds):
    video = sorted((row for row in video if row["session"] == session), key=lambda row: int(row["seq"]))
    sent = {int(row["seq"]): row for row in video}
    if len(sent) != len(video):
        raise ValueError("duplicate video sequence numbers in the selected session")
    decisions = sorted(
        (row for row in scout if row["session"] == session and row["seq"] and int(row["seq"]) in sent),
        key=lambda row: int(row["decision_unix_ns"]),
    )
    first_use = {}
    by_seq = {}
    for row in decisions:
        seq = int(row["seq"])
        first_use.setdefault(seq, row)
        by_seq.setdefault(seq, []).append(row)

    responses = []
    start = 0
    while start < len(video):
        state = video[start]["video_state"]
        end = start + 1
        while end < len(video) and video[end]["video_state"] == state:
            end += 1
        if start and {state, video[start - 1]["video_state"]} == {"paused", "playing"}:
            epoch = sorted(
                (row for sample in video[start:end] for row in by_seq.get(int(sample["seq"]), ())
                 if row["video_state"] == state),
                key=lambda row: int(row["decision_unix_ns"]),
            )
            responses.append(reaction(video[start], epoch, thresholds))
        start = end

    return video, decisions, first_use, responses


def percentile95(values):
    ordered = sorted(values)
    index = 0.95 * (len(ordered) - 1)
    lower, upper = math.floor(index), math.ceil(index)
    return ordered[lower] + (index - lower) * (ordered[upper] - ordered[lower])


def summarize(label, values):
    if values:
        print(f"{label}: n={len(values)}, median={median(values):.1f} ms, "
              f"p95={percentile95(values):.1f} ms, max={max(values):.1f} ms")
    else:
        print(f"{label}: no observations")


def render(output, times, delays, polls, decisions, responses, start_ns, thresholds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    event_height = max(2.1, 1.3 + 0.32 * len(responses))
    fig = plt.figure(figsize=(11, 7 + event_height), layout="constrained")
    grid = fig.add_gridspec(4, 1, height_ratios=[2.1, 2.1, 2.1, event_height])
    delay_axis = fig.add_subplot(grid[0])
    linear_axis = fig.add_subplot(grid[1], sharex=delay_axis)
    angular_axis = fig.add_subplot(grid[2], sharex=delay_axis)
    event_axis = fig.add_subplot(grid[3])
    timeline_axes = (delay_axis, linear_axis, angular_axis)
    for axis in timeline_axes[:2]:
        axis.tick_params(labelbottom=False)
    angular_axis.set_xlabel("Elapsed wall time from first video packet (s)")
    def seconds(stamp):
        return (int(stamp) - start_ns) / 1e9

    delay_axis.plot(times, delays, ".", label="Video send → SCOUT decision", markersize=3)
    if polls:
        delay_axis.plot(*zip(*polls), ".", label="Video send → SCOUT packet poll", markersize=3)
    delay_axis.set_ylabel("Delay (ms)")
    delay_axis.legend(loc="upper right")

    decision_times = [seconds(row["decision_unix_ns"]) for row in decisions]
    for index, axis in enumerate((linear_axis, angular_axis)):
        for prefix, label in (("command", "Command"), ("odom", "Odometry")):
            values = [velocity(row, prefix) or (math.nan, math.nan) for row in decisions]
            axis.plot(decision_times, [value[index] for value in values], label=label)
        for direction in (-1, 1):
            axis.axhline(direction * thresholds[index], color="0.55", linewidth=0.8, linestyle=":")
        axis.legend(loc="upper right")
    linear_axis.set_ylabel("Linear speed (m/s)")
    angular_axis.set_ylabel("Yaw rate (rad/s)")

    event_labels = []
    for index, response in enumerate(responses):
        start = seconds(response.send_ns)
        color = "tab:purple" if response.kind == "pause" else "tab:green"
        for axis in timeline_axes:
            axis.axvline(start, color=color, alpha=0.45, linestyle="--")
        event_labels.append(f"{response.kind.capitalize()} at video {response.video_s:.2f} s")
        for stamp, marker, series in ((response.decision_ns, "s", "Control decision"),
                                      (response.motion_ns, "o", "Odometry response")):
            delay = milliseconds(stamp, response.send_ns)
            if delay is not None:
                event_axis.plot(delay, index, marker=marker, linestyle="none", color=color, label=series)
        if response.motion_ns is None:
            event_axis.annotate(response.motion_status, (1, index), xycoords=("axes fraction", "data"),
                                xytext=(-3, 0), textcoords="offset points", ha="right", va="center",
                                fontsize=8, color="0.35")

    if responses:
        event_axis.axvline(0, color="0.5", linewidth=0.8)
        event_axis.set_yticks(range(len(event_labels)), event_labels)
        event_axis.set_ylim(len(event_labels) - 0.5, -0.5)
        event_axis.set_xlabel("Time from first video packet in new state (ms)")
        handles, labels = event_axis.get_legend_handles_labels()
        if handles:
            legend = dict(zip(labels, handles))
            event_axis.legend(legend.values(), legend.keys(), loc="lower right",
                              bbox_to_anchor=(1, 1), ncols=2)
    else:
        event_axis.text(0.5, 0.5, "No pause or resume transitions", transform=event_axis.transAxes,
                        ha="center", va="center")
        event_axis.set_axis_off()
    for axis in (*timeline_axes, event_axis):
        axis.grid(alpha=0.2)
    fig.suptitle("SCOUT MINI playback synchronization")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def nonnegative(value):
    result = float(value)
    if not 0 <= result < math.inf:
        raise argparse.ArgumentTypeError("expected a finite, nonnegative number")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="video-sync.csv")
    parser.add_argument("scout", type=Path, help="scout-sync.csv")
    parser.add_argument("--session", help="session ID when the logs contain multiple common sessions")
    parser.add_argument("--output", type=Path, default=Path("sync-analysis.png"))
    parser.add_argument("--linear-threshold", type=nonnegative, default=0.02, help="motion threshold in m/s")
    parser.add_argument("--angular-threshold", type=nonnegative, default=0.05, help="motion threshold in rad/s")
    args = parser.parse_args()
    try:
        if args.output.exists() and any(args.output.samefile(path) for path in (args.video, args.scout)):
            raise ValueError("the plot output must be a different file from the input logs")
        video = read_log(args.video, VIDEO_COLUMNS)
        scout = read_log(args.scout, SCOUT_COLUMNS)
        sessions = sorted({row["session"] for row in video} & {row["session"] for row in scout if row["seq"]})
        session = args.session
        if session is None and len(sessions) == 1:
            session = sessions[0]
        if session not in sessions:
            raise ValueError(f"select a common session with --session (available: {', '.join(sessions) or 'none'})")
        thresholds = args.linear_threshold, args.angular_threshold
        video, decisions, first_use, responses = analyze(video, scout, session, thresholds)
        if not first_use:
            raise ValueError("the selected session has no matching (session, seq) pairs")
        start_ns = int(video[0]["send_unix_ns"])
        times, delays, polls = [], [], []
        for sample in video:
            row = first_use.get(int(sample["seq"]))
            if row is None:
                continue
            sent_ns = int(sample["send_unix_ns"])
            elapsed = (sent_ns - start_ns) / 1e9
            times.append(elapsed)
            delays.append(milliseconds(int(row["decision_unix_ns"]), sent_ns))
            if row["poll_unix_ns"]:
                polls.append((elapsed, milliseconds(int(row["poll_unix_ns"]), sent_ns)))

        print(f"Session {session}: {len(first_use)}/{len(video)} sent sequences used in SCOUT decisions")
        summarize("Send → decision", delays)
        summarize("Send → packet poll", [delay for _, delay in polls])
        if min(delays + [delay for _, delay in polls]) < 0:
            print("Negative cross-PC delay observed. Check the two PC clocks.", file=sys.stderr)
        for response in responses:
            def show(stamp):
                delay = milliseconds(stamp, response.send_ns)
                return "n/a" if delay is None else f"{delay:.1f} ms"

            local_ms = (milliseconds(response.motion_ns, response.decision_ns)
                        if response.decision_ns is not None else None)
            local = f" | decision → odom {local_ms:.1f} ms" if local_ms is not None else ""
            print(f"{response.kind.capitalize()} at video {response.video_s:.3f} s | "
                  f"decision {show(response.decision_ns)} | odom {show(response.motion_ns)} "
                  f"({response.motion_status}){local}")
        render(args.output, times, delays, polls, decisions, responses, start_ns, thresholds)
        print(f"Plot saved to {args.output}")
    except (OSError, ValueError, csv.Error, ImportError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
