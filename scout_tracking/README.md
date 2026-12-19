# Live SCOUT MINI tracking

`scout_tracking/track_scout.py` uses the same frame-to-CSV pattern as Jerry tracking.
An oriented ArUco marker supplies the robot's center and heading, including
when it is stationary, turning in place, or reversing. This tracker uses
OpenCV 4.8+ and NumPy. Run the commands below from the repository root.

```bash
pip install 'opencv-python>=4.8'
python scout_tracking/track_scout.py marker scout-marker.png
```

1. Print the marker with its white border. Mount it flat, centered above the
   chassis center, with the top edge of the printed image facing the robot's front.
2. Fix a camera with a clear view of the stage. In a frame from that camera,
   record four pixel `u v` pairs corresponding to stage coordinates
   `(0,0), (width,0), (width,depth), (0,depth)` in that order. Observe the
   reference points at the **same height as the mounted marker** above those
   floor positions. Use the same camera position, zoom, and frame resolution
   for calibration and tracking. For a lens with noticeable distortion, use
   a rectified feed for both.
3. Replace the example pixel pairs below with the measured pairs. Width and
   depth default to 3 m and 2 m, matching Task 2. Press Q or Esc to close the
   preview, or Ctrl+C to stop a headless run.

```bash
python scout_tracking/track_scout.py track --source 0 --preview \
  --stage-corners 100 650 1100 650 1000 180 200 180 > scout_pose.csv
```

CSV columns are `frame,time_s,visible,x_m,y_m,yaw_rad`. Time is elapsed
monotonic time at frame receipt, including when reading a recorded file.
Positions use the Task 2 stage axes, with +X toward the audience's right
and +Y toward the screen. Yaw is in radians from +X toward +Y.
A missing or duplicated marker ID yields `visible=0` and empty pose fields.

## Camera PC → SCOUT PC UDP stream

Connect both PCs to the same network and allow inbound UDP on port 5005
on the SCOUT PC. Start the listener first. On the camera PC, add
`--udp-host` with the SCOUT PC's IPv4 address or a hostname resolving to IPv4.
Use `--udp-port` to override 5005. The sender chooses its own source port.
For loopback testing, use `127.0.0.1` and run both commands on the same PC.

```bash
python scout_tracking/track_scout.py track --source 0 \
  --stage-corners 100 650 1100 650 1000 180 200 180 \
  --udp-host 192.168.1.42 --udp-port 5005 > scout_pose.csv
```

Replace the example address and stage calibration with your own. The
tracker still writes CSV to stdout. The UDP output requires no ROS runtime.
Each processed frame produces one UDP datagram containing one UTF-8 JSON
object. There is no handshake, acknowledgement, or retransmission. Use a
trusted LAN because the stream carries unauthenticated plaintext.

### Packet format v1

```json
{"version":1,"session_id":"c6e41149dcf549a5846fba615f647de3","seq":42,"received_unix_ns":"1796000000123456789","frame_id":"map","marker_id":0,"pose":{"x_m":1.35,"y_m":0.85,"yaw_rad":1.57}}
```

| Field | Meaning |
|---|---|
| `version` | Protocol version, integer `1`. |
| `session_id` | Random 32-character hexadecimal ID generated at sender startup. |
| `seq` | Zero-based frame sequence within the session. Increments for every processed frame. |
| `received_unix_ns` | Unix wall-clock nanoseconds as a decimal string to preserve integer precision. Sampled on the camera PC immediately after OpenCV delivers the frame and before detection. Camera buffering and exposure-to-host delay are outside this timestamp. |
| `frame_id` | `map`, the calibrated stage frame. |
| `marker_id` | Configured ArUco ID, integer 0–49. |
| `pose` | Robot center in stage meters and yaw in radians in [−π, π], from +X toward +Y. JSON `null` indicates an unavailable estimate for this frame. |

### Receiving

The following CLI snippet prints packets on the SCOUT PC for a connectivity check.

```bash
python3 - <<'PY'
import json
import socket

with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
    receiver.bind(("0.0.0.0", 5005))
    while True:
        payload, peer = receiver.recvfrom(2048)
        try:
            packet = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            continue
        if isinstance(packet, dict) and packet.get("version") == 1:
            print(peer, packet.get("seq"), packet.get("pose"), flush=True)
PY
```

For the future SCOUT PC receiver, validate the sender address, version, frame,
marker ID, and pose fields. Within a session, discard duplicate or older
sequence numbers and accept gaps. When the configured sender restarts, reset
sequence tracking for the new session and ignore delayed packets from the old
one. Treat `pose: null` as an explicit lost observation. Track the age of
the last valid pose and use a local monotonic receive timeout to detect
complete stream silence, including camera stalls. Synchronize the two PC
clocks before using the packet timestamp to reject delayed measurements.
With a video file, frames are processed as fast as possible and stamped on
readback. The stream provides absolute planar pose for localization fusion.

## SCOUT PC timed trajectory follower

`scout_tracking/follow_plan.py` runs on a ROS 2 SCOUT PC. It samples
the existing `robot_world.csv` by elapsed time, interpolates position, heading
and feed-forward velocity, and applies odometry feedback for a skid-steer base.
Signed velocity supports reversing. The CSV columns are
`time_s,x_m,y_m,heading_rad,v_ms,w_rads`, with increasing time in seconds,
positions in meters, and headings in radians. The first sample establishes
elapsed time zero. Use the original CSV on the SCOUT PC.

### Start a run

1. Source the ROS 2 installation and the SCOUT driver workspace. Verify the
   driver publishes `nav_msgs/msg/Odometry` on `/odom` and subscribes to
   `geometry_msgs/msg/Twist` on `/cmd_vel`. Use `--odom-topic` and
   `--cmd-topic` if the names differ. The driver must stop the base on command
   timeout, and the follower should have exclusive command authority during a run.
2. Place the chassis center at the CSV's first stage position and point the
   chassis along the first heading. For the provided plan this is
   `(1.500 m, 1.000 m, 0.000 rad)`, with yaw zero pointing along stage +X.
   The follower aligns the first accepted odom pose to this planned pose.
   A starting placement error and subsequent odometry drift carry into the
   estimated stage pose.
3. Validate the CSV, then run the follower. It starts its clock when fresh
   odometry is ready and, with motion enabled, when the velocity subscriber
   is discovered. Start with the wheels clear or on a clear test stage.

```bash
python3 scout_tracking/follow_plan.py /path/to/robot_world.csv --check-plan
python3 scout_tracking/follow_plan.py /path/to/robot_world.csv --enable-motion
```

Run without `--enable-motion` to inspect the follower's error and command
logs with no velocity publication. If the chassis stays stationary, the
timed reference can move far enough to trigger the tracking error limit.
The follower uses valid, increasing ROS header timestamps and nonempty,
stable odometry frame IDs. The driver and follower must share a ROS time base.
The control timer and trajectory elapsed time use monotonic time.

The default loop rate is 25 Hz. Commands go to `linear.x` and `angular.z`
with speed limits of 1.0 m/s and 2.1 rad/s, and slew limits of 1.6 m/s²
and 7.2 rad/s². These defaults cover the higher-speed planned-events
trajectory. Set the limits to suit the actual chassis response. Odometry older than 0.25 s, position error above 0.35 m,
heading error above 0.8 rad, or loss of the velocity subscriber aborts the
run. The follower commands zero on abort, at the final timestamp, and on
Ctrl+C, and requires a new invocation to restart. At the last timestamp it
reports the final error without extending the trajectory. Use `--help` for
limit overrides. The follower tracks a fixed plan and uses odometry for
feedback. Collision avoidance requires a separate input and planner.

## Synchronize motion to video playback

The video PC is the clock source. The SCOUT PC samples the CSV at the
latest video position and continues to use local `/odom` for pose feedback.
Use the same timeline for the video and plan. Video time zero maps to the
first CSV row. Use a matching video cut if the plan starts partway through
the original footage.

1. On the video PC (Linux or macOS), start mpv **paused at the beginning**.
   Use a private, unused local Unix socket path for mpv IPC.

   ```bash
   mpv --no-config --pause --keep-open=yes \
     --input-ipc-server="$HOME/.scout-mpv.sock" /path/to/video.mp4
   ```

2. On the SCOUT PC, allow inbound UDP port 5006 and start the follower.
   Replace the example IP with the video PC's address. Omit
   `--enable-motion` for a dry run.

   ```bash
   python3 scout_tracking/follow_plan.py /path/to/robot_world.csv \
     --sync-from 192.168.1.41 --enable-motion
   ```

3. On the video PC, start the bridge in a second terminal. Replace the
   example IP with the SCOUT PC's address.

   ```bash
   python3 scout_tracking/playback_sync.py \
     --ipc "$HOME/.scout-mpv.sock" --host 192.168.1.42
   ```

4. Wait for **Playback synchronized at start; ready to play** on the SCOUT
   PC, then use Space in mpv to play or pause. At pause the follower sends
   zero velocity and clears its command ramp. At resume it samples the
   current video time and ramps up from zero. The follower ends at the
   plan or video end. With no `--sync-from`, the original elapsed-time
   mode is used.

Playback sync v1 is a separate UDP stream from camera pose. Each datagram
contains a UTF-8 JSON object with integer `version: 1`, a 32-character
hexadecimal `session` ID, increasing integer `seq`, `position_s` in seconds,
and `state` (`waiting`, `paused`, `playing`, `ended`, or `invalid`).
The bridge samples mpv at approximately 25 Hz. The SCOUT PC accepts packets
from the configured source IP and uses its local monotonic time for a
receive watchdog. The two PCs do not need synchronized wall clocks.
The video clock is sampled as received, so there is a delay from mpv
sampling, transport, the control loop and chassis response.

Playback must run at 1×. Seeking or changing speed invalidates the
sender session. A sender restart, an unexpected position jump or a stream
timeout after arming aborts the run and sends zero velocity. Reposition
the robot and restart from the paused video start after an abort.
Use the same trusted LAN as the camera stream. For testing on one PC,
set `--sync-from` and `--host` to `127.0.0.1`.

### Record synchronization on both PCs

Add `--sync-log video-sync.csv` to the video PC's `playback_sync.py`
command and `--sync-log scout-sync.csv` to the SCOUT PC's
`follow_plan.py` command. To reuse an existing filename, add `--overwrite` to
the command on that PC. For example, use
`--sync-log scout-sync.csv --overwrite` on the SCOUT PC.
This replaces the previous log with the current run. The logs also work
with a dry run, where the SCOUT log has `published=0`.

Copy both logs to the same machine and join on `(session, seq)`. The
video log has one row per datagram sent, and the SCOUT log has one row
per tracking or hold decision plus the terminal decision. A packet may
be used on more than one tick. A sent sequence absent from the SCOUT
log may have been superseded before use, skipped while waiting to arm,
or lost on the network.

| Question | What to compare |
|---|---|
| When did SCOUT act on the video state? | For each sequence's first use, subtract `send_unix_ns` from `decision_unix_ns` and divide by 1,000,000 for milliseconds. Synchronize both PC clocks first and verify their offset is small relative to the delay being measured. |
| How much time passed on the SCOUT PC before the decision? | `poll_to_decision_ms` uses a local monotonic clock and includes reuse of a sample on subsequent ticks. `poll_unix_ns` records the application observing the packet, after any network and socket queue delays. |
| What happened at pause or resume? | Find the first `paused` video row and the first corresponding `paused` SCOUT decision with zero command. After resume, inspect `tracking` rows and the velocity ramp. Use `odom_v_m_s` and `odom_w_rad_s` to inspect when the reported motion settles or resumes. |
| How closely did the robot follow the trajectory? | Compare `ref_*` with `odom_*` on each SCOUT row. Both poses use stage coordinates. `odom_stamp_ros_ns` identifies the odometry message used. |

These timestamps measure software synchronization and odometry feedback.
To measure screen-to-chassis delay, use a single camera that sees both
the display and the robot.

### Analyze a recorded run

On a machine with both logs and Matplotlib installed, run:

```bash
python3 -m pip install matplotlib
python3 scout_tracking/analyze_sync.py video-sync.csv scout-sync.csv \
  --output sync-analysis.png
```

The tool prints the median, 95th percentile, and maximum delay for the
first SCOUT decision per matching `(session, seq)`. It also reports each
pause and resume from the first video packet in the new state to the first
corresponding control decision and to the first observed odometry response.
The plot shows the delay over time, commanded and reported velocities, and
the three timestamps for each transition. Use `--session SESSION_ID` if
both logs contain multiple common sessions.

By default, the odometry counts as moving when the absolute linear speed
exceeds 0.02 m/s or the absolute yaw rate exceeds 0.05 rad/s. Adjust these
with `--linear-threshold` and `--angular-threshold` to match your base.
The tool requires a change from the odometry state at the first control
decision and a newer odometry sample. It reports no physical response time
for a dry run, an already-stopped pause, or a transition without a qualifying
measurement. The initial paused state is setup. When the plan holds
position after resume, the odometry response includes that planned wait.
These timings begin when
the video PC sends the first packet carrying the new state. Synchronize
the PC clocks for cross-machine timing, and use a camera observing both
the display and vehicle to measure physical screen-to-chassis delay.

## Interactive stage calibration and automatic initial positioning

The default stage is 3 m along +X and 2 m along +Y. On the camera PC,
start the tracker in interactive calibration mode. Replace the example
destination with the SCOUT PC's IP.

```bash
python3 scout_tracking/track_scout.py track --source 0 \
  --select-stage --save-calibration stage.json --udp-host 192.168.1.42
```

Click the four corners in coordinate order: audience-left near corner
(0,0), audience-right near corner (3,0), audience-right far corner (3,2),
and audience-left far corner (0,2). Use references vertically above
the floor corners at the same height as the marker, as described in the
camera calibration instructions. Right-click to undo a point, R to
reset, Enter to confirm, or Esc to cancel. The live view shows the yellow
stage outline, blue center and +X heading, and the green robot heading.
The saved calibration includes the image resolution. Recalibrate if
the camera or zoom changes.

To reuse the same camera calibration:

```bash
python3 scout_tracking/track_scout.py track --source 0 \
  --calibration stage.json --preview --udp-host 192.168.1.42
```

On SCOUT PC, allow inbound UDP 5005 from the camera PC and add
`--vision-from` to the timed follower. For a synchronized run, keep mpv
paused at the start, start both streams, then run:

```bash
python3 scout_tracking/follow_plan.py /path/to/robot_world.csv \
  --vision-from 192.168.1.43 --sync-from 192.168.1.41 --enable-motion
```

The camera and video PC addresses can be identical if one PC handles
both. The follower uses absolute ArUco pose to drive to the first
CSV pose. For the supplied plans, this is (1.5 m, 1.0 m, 0 rad),
the stage center facing +X. It turns toward the target, approaches
at up to 0.2 m/s, then aligns yaw at up to 0.6 rad/s. When the camera
pose is within 3 cm and 0.06 rad (about 3.4 degrees) and odometry
reports the base stationary for 0.4 s, it anchors the current odometry
to the measured stage pose. Wait for **Playback synchronized at start;
ready to play** before starting mpv. For independent timed execution
omit `--sync-from`, in which case the plan starts after alignment.
The plan follower then uses odometry feedback, with the camera-derived
starting transform.

The automatic approach requires a clear stage and the robot center
inside the boundary inset by 0.45 m. This inset allows space for the
chassis when turning. If the marker disappears, the camera sender
restarts, odometry becomes stale, or video starts during alignment,
the follower aborts and commands zero. Adjust the stage dimensions,
marker ID and initialization tolerances via `--help`. With no
`--enable-motion` the follower computes positioning commands without
publishing them. In that mode an off-target robot will wait for motion
until moved manually to the initial pose.
