# SCOUT MINI tracking and video-synchronized motion

This workflow calibrates a fixed camera over the stage, streams the SCOUT
MINI's absolute pose using ArUco, automatically aligns the robot to the first
pose in a timed plan, and executes the plan with ROS 2 odometry feedback
while following the video playback clock.

```mermaid
flowchart LR
    CAM["Fixed camera<br/>ArUco tracking"] -->|"UDP 5005<br/>Stage pose"| INIT["Initial positioning<br/>and odom alignment"]
    VIDEO["mpv playback"] -->|"UDP 5006<br/>Video clock"| FOLLOW["Trajectory follower<br/>25 Hz"]
    PLAN["robot_world.csv"] --> FOLLOW
    INIT --> FOLLOW
    CAM -->|"Ongoing pose corrections"| FOLLOW
    FOLLOW -->|"/cmd_vel"| ROBOT["SCOUT MINI"]
    ROBOT -->|"/odom"| FOLLOW
```

The camera provides absolute position and yaw for initial positioning and
ongoing correction of odometry drift. The trajectory follower uses the
robot's own `/odom` transformed into the stage frame, updating that
transform as valid ArUco observations arrive. Odometry propagates motion
between camera measurements and during temporary marker occlusion.

## 1. Prepare the PCs and stage

Run the following commands from the repository root.

| Machine | Example IPv4 address | Responsibilities |
|---|---|---|
| Camera / video PC | `192.168.1.41` | Camera, ArUco tracking, mpv playback and synchronization bridge |
| SCOUT PC | `192.168.1.42` | SCOUT ROS 2 driver, initial positioning and trajectory follower |

The camera and video player may also run on separate PCs. Replace the
addresses in the examples with the actual addresses. Connect the PCs to the
same trusted LAN and allow inbound UDP on ports 5005 and 5006 on the SCOUT PC.

On the camera PC, install OpenCV 4.8+ and NumPy. The video PC needs mpv
with Unix-socket IPC (Linux or macOS).

Generate ArUco marker:

```bash
python3 -m pip install 'opencv-python>=4.8'
python3 scout_tracking/track_scout.py marker scout-marker.png
```

Print the marker with its white border. Mount it flat and centered above
the chassis center, with the top edge of the printed image facing the
robot's front. The default marker ID is 0. If using another ID, specify
`--marker-id` on the tracker and `--vision-marker-id` on the follower.

On the SCOUT PC, source the ROS 2 and SCOUT driver environments.
Verify that the driver publishes `nav_msgs/msg/Odometry` on `/odom` and
subscribes to `geometry_msgs/msg/Twist` on `/cmd_vel`. Use
`--odom-topic` and `--cmd-topic` if the names differ. The driver and
follower must share a ROS time base. Enable the driver's command timeout
and give the follower exclusive velocity command authority during a run.

The default stage coordinate system is 3 m along +X (audience left to
right) and 2 m along +Y (towards the screen). Yaw increases from +X
towards +Y, in radians. The target starting pose of the supplied plans is
`(1.5 m, 1.0 m, 0 rad)`, at the center of the stage facing +X.

Use matching video and trajectory timelines. Video time zero corresponds
to the first row of `robot_world.csv`.

## 2. Calibrate the camera

Fix the camera with a clear view of the entire stage. The four calibration
points must be vertically above the floor corners at the same height as
the mounted marker. Keep camera position, zoom and resolution fixed
throughout calibration and tracking. Use a rectified feed for both
when the lens introduces noticeable distortion.

On the camera PC, open the interactive calibration window.

```bash
python3 scout_tracking/track_scout.py track --source 0 \
  --select-stage --save-calibration stage.json
```

Click these corners in order:

| Click | Stage coordinate | Physical corner |
|---|---|---|
| 1 | (0, 0) | Audience-left near |
| 2 | (3, 0) | Audience-right near |
| 3 | (3, 2) | Audience-right far |
| 4 | (0, 2) | Audience-left far |

Right-click to undo a point, press R to reset, Enter to confirm, or Esc to
cancel. The preview shows the yellow stage outline, blue center and +X
heading, and green robot heading. Verify the overlay and the reported pose
before pressing Q or Esc to exit. The calibration JSON stores the corners,
stage dimensions and image resolution. Recalibrate when the camera position
or zoom changes.

If using measured pixel coordinates directly, the equivalent option is
`--stage-corners u1 v1 u2 v2 u3 v3 u4 v4`.

## 3. Set up the camera pose UDP stream

Reuse the saved calibration on the camera PC with the following command.
Start the SCOUT follower in Step 5 before starting this stream so the
receiver is listening.

```bash
python3 scout_tracking/track_scout.py track --source 0 \
  --calibration stage.json --preview \
  --udp-host 192.168.1.42 --udp-port 5005 > scout_pose.csv
```

Every processed camera frame produces a UDP datagram containing the
absolute stage pose. The tracker also writes CSV to stdout with
`frame,time_s,visible,x_m,y_m,yaw_rad`. Time is elapsed monotonic time
at frame receipt. A missing or duplicated marker yields `visible=0`
and empty pose fields. Press Q or Esc to close the preview, or Ctrl+C
to stop a headless run.

The receiver port defaults to 5005. Change both `--udp-port` on the
camera PC and `--vision-port` on the follower when using another port.

## 4. Prepare synchronized video playback

On the video PC, open the matching video in mpv, paused at the beginning.
Choose a private, unused local Unix socket path.

```bash
mpv --no-config --pause --keep-open=yes \
  --input-ipc-server="$HOME/.scout-mpv.sock" /path/to/video.mp4
```

Keep the video paused until initial positioning is complete. Once the
SCOUT follower in Step 5 is running, start the synchronization bridge
in a separate video PC terminal.

```bash
python3 scout_tracking/playback_sync.py \
  --ipc "$HOME/.scout-mpv.sock" --host 192.168.1.42 \
  --sync-log video-sync.csv
```

The bridge sends the current playback position and state approximately
25 times per second to UDP port 5006. Add `--overwrite` to reuse an
existing synchronization log filename. To change the playback port,
use `--port` on the bridge and `--sync-port` on the follower.

## 5. Start the SCOUT follower and automatically align the robot

On the SCOUT PC, validate the trajectory CSV.

```bash
python3 scout_tracking/follow_plan.py /path/to/robot_world.csv --check-plan
```

The CSV contains `time_s,x_m,y_m,heading_rad,v_ms,w_rads`. Time increases
in seconds, positions are in meters, heading is in radians, and signed
linear velocity allows reversing. The first sample establishes the
trajectory's time zero.

Place the robot within the calibrated stage with a clear path to the
starting pose. The automatic approach requires the robot center to
stay at least 0.45 m from the stage edges during initialization, allowing
room for the chassis to turn.

Start the follower.

```bash
python3 scout_tracking/follow_plan.py /path/to/robot_world.csv \
  --vision-from 192.168.1.41 --sync-from 192.168.1.41 \
  --sync-log scout-sync.csv --enable-motion
```

Start the camera stream from Step 3 and the video bridge from Step 4.
Keep mpv paused at the beginning. The follower waits for fresh odometry,
the velocity subscriber, a paused video clock and valid camera pose.

The robot then turns toward the first CSV position, approaches it at up
to 0.2 m/s, and aligns to the initial yaw at up to 0.6 rad/s. When the
camera pose is within 3 cm and 0.06 rad (about 3.4 degrees) of the target
and odometry reports the base stationary for 0.4 s, the follower aligns
the current odometry pose to the measured camera pose in the stage frame.

Wait for both messages on the SCOUT PC:

- `ArUco initial pose aligned`
- `Playback synchronized at start; ready to play`

If ArUco pose disappears, the camera sender restarts, odometry becomes
stale, or video playback begins during alignment, the follower aborts
and commands zero velocity. Restart from the paused video start after
resolving the failure.

Omit `--enable-motion` for a dry run. Automatic positioning will compute
commands without publishing them. A robot that remains off-target
will wait for initialization until it is moved manually to the target.
Use `--help` to configure stage dimensions, marker ID, visual timeout
and initial pose tolerances.

## 6. Execute the synchronized trajectory

Press Space in mpv to begin. The SCOUT PC samples the CSV at the latest
received video position, interpolates the reference position, heading
and feed-forward velocities, and uses `/odom` to correct pose errors.
It publishes `linear.x` and `angular.z` to `/cmd_vel` at 25 Hz.

| Setting | Default |
|---|---:|
| Control rate | 25 Hz |
| Maximum linear speed | 1.0 m/s |
| Maximum angular speed | 2.1 rad/s |
| Maximum linear acceleration | 1.6 m/s² |
| Maximum angular acceleration | 7.2 rad/s² |
| Position error abort threshold | 0.35 m |
| Heading error abort threshold | 0.8 rad |
| Odometry timeout | 0.25 s |
| Playback stream timeout | 0.30 s |

The default motion limits cover the higher-speed planned-events trajectory.
Set `--max-v`, `--max-w`, `--max-accel` and `--max-yaw-accel` to suit
the actual chassis response. The follower requires valid, increasing
ROS odometry timestamps and stable, nonempty odometry frame IDs.

During the run:

- **Pause.** The SCOUT follower sends zero velocity and clears the command
  ramp. The plan time remains at the current video position.
- **Resume.** The follower samples the current video position and ramps
  the velocity up from zero.
- **End.** The follower sends zero velocity at the last plan timestamp
  or when the video ends.
- **Abort.** Stale odometry, excessive tracking error, loss of the velocity
  subscriber, playback sender restart, an unexpected video position jump
  or stream timeout stops the run. Ctrl+C also stops the follower.

Playback must run at 1×. Seeking or changing playback speed invalidates
the sender session. Restart the streams and follower from the paused
start after an abort. The video clock is used as received, with delay
from sampling, network transport, the control loop and chassis response.

### Continuous ArUco correction during trajectory following

With `--vision-from`, the follower keeps receiving ArUco poses throughout
the run, including pauses. It compares each new observation with odometry
at the observation's estimated time, corrects position and wrapped yaw,
and updates the transform used by subsequent odometry samples. The default
gain is 0.2 per accepted camera observation. Each correction is limited
to 3 cm and 0.04 rad to reduce abrupt changes in the reference frame.

| Vision setting | Default |
|---|---:|
| `--vision-gain` | 0.2 |
| `--vision-position-gate` | 0.35 m |
| `--vision-yaw-gate` | 0.6 rad |
| `--vision-timeout` | 0.30 s |
| `--vision-latency` | 0 s |

Observations outside the stage or above the innovation thresholds are
rejected. If the marker disappears or the camera stream goes silent, the
follower propagates odometry from the most recent accepted alignment.
Valid observations resume correction when the same camera session returns.
If the camera sender restarts, the follower aborts because the calibration
may have changed. The existing odometry timeout and tracking error limits
remain active.

Set `--vision-latency` to the measured camera-to-receiver delay in seconds
to compare the visual pose against interpolated historical odometry.
By default the local packet poll time is the observation time. This avoids
depending on synchronized PC wall clocks but introduces motion-dependent
error when visual delivery is delayed. The latency option compensates for
a fixed measured delay. Actual jitter and chassis behavior require
hardware validation.

The fixed trajectory also requires a clear stage, because obstacle
avoidance needs separate input and planning.

### Independent execution modes

To execute using only odometry and the local elapsed-time clock, manually
place the robot at the starting stage pose and run:

```bash
python3 scout_tracking/follow_plan.py /path/to/robot_world.csv --enable-motion
```

Add `--sync-from 192.168.1.41` to use the video clock with manual initial
placement. Add `--vision-from 192.168.1.41` to initialize using
ArUco and continuously correct odometry. With ArUco and no video clock, the timed trajectory starts
automatically when initial positioning is complete.

## 7. Record and analyze synchronization

The synchronized commands in Steps 4 and 5 already include
`--sync-log video-sync.csv` and `--sync-log scout-sync.csv`. Add
`--overwrite` on each PC if reusing the previous run's filename.
Dry runs also produce logs with `published=0` on the SCOUT side.

Copy both files to a single machine. To measure cross-PC delay, synchronize
the two PC clocks first and verify that their offset is small relative
to the expected delay.

```bash
python3 -m pip install matplotlib
python3 scout_tracking/analyze_sync.py video-sync.csv scout-sync.csv \
  --output sync-analysis.png
```

The tool joins the logs by `(session, seq)`. The video log has one row
per sent datagram. The SCOUT log records control decisions and a terminal
decision. A packet may be used on several ticks, and an unmatched sequence
may have been superseded, skipped while waiting to arm, or lost in transit.

| Measurement | Interpretation |
|---|---|
| Send → SCOUT packet poll | Application-level receipt after network and socket queue delays |
| Send → SCOUT decision | First decision per matched sequence, reported as median, P95 and maximum |
| Pause or resume response | Time from the first video packet in the new state to the corresponding control decision |
| Odometry response | Time until a newer odometry sample crosses the motion threshold |
| `ref_*` vs. `odom_*` | Reference and estimated robot pose in stage coordinates, including vision corrections when enabled |
| `uncorrected_*` vs. `odom_*` | Initial-alignment-only odometry compared with continuously corrected odometry |
| `vision_status`, `vision_*` | Accepted or rejected correction state, camera session/sequence, pose and innovation |

The analysis plot also compares commanded and measured linear and angular
velocities. Motion thresholds default to 0.02 m/s and 0.05 rad/s and can
be adjusted with `--linear-threshold` and `--angular-threshold`. Use
`--session SESSION_ID` if both logs contain multiple common sessions.
The tool reports unavailable motion response times for dry runs, robots
already at the requested motion state, or transitions without qualifying
odometry measurements. If the plan holds position after resume, the
reported odometry response includes the planned wait.

The timestamps measure software synchronization and odometry feedback.
To measure physical screen-to-chassis delay, record the display and robot
with the same camera.

## UDP protocol reference

Both streams use one UTF-8 JSON object per UDP datagram without
acknowledgements or retransmission. Restrict them to a trusted LAN.
For loopback testing, use `127.0.0.1` for the sending and receiving
host addresses.

### Camera pose (UDP 5005)

```json
{"version":1,"session_id":"c6e41149dcf549a5846fba615f647de3","seq":42,"received_unix_ns":"1796000000123456789","frame_id":"map","marker_id":0,"pose":{"x_m":1.35,"y_m":0.85,"yaw_rad":1.57}}
```

| Field | Meaning |
|---|---|
| `version` | Integer protocol version 1 |
| `session_id` | Random 32-character hexadecimal sender session ID |
| `seq` | Zero-based frame sequence within the session |
| `received_unix_ns` | Unix wall-clock nanoseconds encoded as a decimal string, sampled immediately after OpenCV delivers the frame and before detection |
| `frame_id` | `map`, the calibrated stage frame |
| `marker_id` | Configured ArUco ID, integer 0–49 |
| `pose` | Center in stage meters and yaw in radians in [−π, π], or JSON `null` if unavailable |

The camera timestamp excludes exposure-to-host delay and camera buffering.
Video files are processed as fast as possible and stamped on readback.
The SCOUT receiver validates the source IP, protocol version, frame and
marker ID, discards nonincreasing sequences in a session, and uses a
local monotonic receive watchdog during initialization and trajectory following.

For a standalone connectivity test, temporarily run this on the SCOUT PC
instead of the follower, since both would listen on port 5005.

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

### Video playback state (UDP 5006)

```json
{"version":1,"session":"c6e41149dcf549a5846fba615f647de3","seq":42,"position_s":1.35,"state":"playing"}
```

| Field | Meaning |
|---|---|
| `version` | Integer protocol version 1 |
| `session` | Random 32-character hexadecimal playback session ID |
| `seq` | Increasing packet sequence within the session |
| `position_s` | Video position in seconds |
| `state` | `waiting`, `paused`, `playing`, `ended`, or `invalid` |

The SCOUT receiver accepts packets from the configured video PC IP and
uses a local monotonic receive watchdog. The two wall clocks do not need
synchronization for following the video clock. Synchronize them for
cross-PC delay analysis.
