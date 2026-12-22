#!/usr/bin/env bash
# Run from the laptop, in the repo root:
#   ./demo.sh VIDEO       open 4 windows: scout (ssh+tmux), video (mpv), track (camera), sync
#   ./demo.sh calibrate   click the 4 stage corners -> stage.json (run BEFORE opening the windows)
#   ./demo.sh marker      write scout-marker.png to print
#   ./demo.sh stop        stop the driver/follower on the Scout
#
# Every window ends in a shell with its own command in history:
#   Ctrl+C (or q in mpv), then ↑ Enter to rerun just that window.
# Subcommands used by the windows (you can type them too, as `demo ...`):
#   scout [up|restart|follow]   video FILE   track   sync   webcam
set -euo pipefail

# ---------- EDIT THESE (each can also be set in the environment as DEMO_<NAME>) ----------
SCOUT="${DEMO_SCOUT:-scoutmini@172.20.10.2}"                   # user@ip of the Scout PC
SCOUT_REPO="${DEMO_SCOUT_REPO:-\$HOME/Jerry-in-the-Room}"      # repo path ON THE SCOUT (keep the \$)
PLAN="${DEMO_PLAN:-full_robot_world.csv}"                      # on the Scout, relative to SCOUT_REPO
DRIVER_CMD="${DEMO_DRIVER_CMD:-ros2 launch scout_base scout_mini_base.launch.py}"
SYNC_TIMEOUT="${DEMO_SYNC_TIMEOUT:-3.0}"                       # follower's --sync-timeout (README default 0.30)
VISION="${DEMO_VISION:-1}"                                     # 1 = ArUco camera init + correction, 0 = video clock only
STAGE_JSON="${DEMO_STAGE_JSON:-stage.json}"                    # camera calibration file (in LOCAL_REPO)
LOCAL_REPO="${DEMO_LOCAL_REPO:-$(dirname "$(readlink -f "$0")")}"   # repo path on the laptop
# ------------------------------------------------------------------------------------------

SELF="$(readlink -f "$0")"
SOCK="$HOME/.scout-mpv.sock"
HOST="${SCOUT#*@}"
RUNDIR="${XDG_RUNTIME_DIR:-/tmp}"
export CAM    # /dev/video<CAM>; chosen once by the launcher and inherited by every window

# kitty's TERM is often unknown on remote machines and breaks tmux
rssh() { TERM=xterm-256color ssh "$@"; }
# print the real command (to stderr, so it never lands in a redirected CSV), then run it
run() { { printf '+'; printf ' %q' "$@"; echo; } >&2; "$@"; }

# ======================= Scout side =======================
upload_remote_script() {
  { printf 'cfg_repo=%q\nplan=%q\ndriver=%q\nsync_timeout=%q\nvision=%q\n' \
      "$SCOUT_REPO" "$PLAN" "$DRIVER_CMD" "$SYNC_TIMEOUT" "$VISION"
    cat <<'REMOTE'
action=${1:-up}
eval "repo=$cfg_repo"
laptop=${SSH_CONNECTION%% *}     # the laptop's IP as the Scout sees it

command -v tmux >/dev/null || { echo "tmux is missing on the Scout: sudo apt install tmux"; exit 1; }

follow_cmd() {
  local c="python3 scout_tracking/follow_plan.py '$plan' --sync-from $laptop --sync-log scout-sync.csv --overwrite --sync-timeout $sync_timeout --enable-motion"
  [ "$vision" = 1 ] && c="$c --vision-from $laptop"
  echo "$c"
}

cleanup() {
  tmux kill-session -t scout 2>/dev/null
  local pat='ros2 (launch|run)|--ros-args|scout_base|follow_plan\.py'
  pkill -INT -f "$pat"; sleep 2
  pkill -KILL -f "$pat"
  bash -ic 'ros2 daemon stop' >/dev/null 2>&1   # -i loads ~/.bashrc
}

ensure_can() {
  echo "== CAN =="
  if ip link show can0 up 2>/dev/null | grep -q can0 &&
     ! ip -details link show can0 | grep -q BUS-OFF; then
    echo "can0 already up"
  else
    sudo modprobe gs_usb
    sudo ip link set can0 down 2>/dev/null
    sudo ip link set can0 up type can bitrate 500000 ||
      { echo "Could not bring up can0 (USB-CAN plugged in?)"; exec bash; }
  fi
  if command -v candump >/dev/null; then
    if [ -n "$(timeout 2 candump -n 1 can0)" ]; then echo "CAN data OK"
    else echo "WARNING: no CAN frames. Is the robot powered on?"; fi
  fi
}

create_session() {
  [ -f "$repo/scout_tracking/follow_plan.py" ] || { echo "No repo at $repo"; exec bash; }
  local top bottom
  top=$(tmux new-session -d -s scout -x 200 -y 50 -P -F '#{pane_id}')
  bottom=$(tmux split-window -v -t "$top" -P -F '#{pane_id}')
  tmux set-option -t scout mouse on
  tmux set-option -t scout @follow "$bottom"          # remember the follower pane
  # tmux panes are normal shells, so ~/.bashrc sets up ROS as usual
  tmux send-keys -t "$top" "cd '$repo'; $driver" Enter
  # --check-plan echoes which plan file is really in use (and shows import errors if the repo is stale)
  tmux send-keys -t "$bottom" "cd '$repo'; clear; python3 scout_tracking/follow_plan.py '$plan' --check-plan; tmux wait-for -S planchk" Enter
  timeout 15 tmux wait-for planchk    # let the check finish so typing never garbles its output
  # Typed but NOT executed: press Enter yourself when the robot is on the stage
  tmux send-keys -t "$bottom" "$(follow_cmd)"
}

type_follow() {   # retype the follower command (e.g. after changing PLAN) without running it
  local pane cur
  pane=$(tmux show-options -qv -t scout @follow 2>/dev/null)
  [ -n "$pane" ] || { echo "No Scout session yet. Run: demo scout"; return 1; }
  cur=$(tmux display-message -p -t "$pane" '#{pane_current_command}')
  case "$cur" in
    bash|zsh|sh|fish) ;;
    *) echo "The follower pane is busy ($cur). Ctrl+C it there first."; return 1 ;;
  esac
  tmux send-keys -t "$pane" C-u "$(follow_cmd)"
  echo "Typed into the follower pane (not run):"; follow_cmd
}

case "$action" in
  stop)    cleanup; echo "Scout stopped."; exit 0 ;;
  follow)  type_follow; exit $? ;;
  restart) ensure_can; echo "== Cleaning up old ROS processes =="; cleanup; create_session ;;
  up)
    if tmux has-session -t scout 2>/dev/null; then
      echo "Reattaching to the running Scout session (driver and follower untouched)."
      echo "Fresh start: demo scout restart    Retype follower command: demo scout follow"
      sleep 1.5
    else
      ensure_can; echo "== Cleaning up old ROS processes =="; cleanup; create_session
    fi ;;
  *) echo "unknown action: $action"; exit 1 ;;
esac
exec tmux attach -d -t scout
REMOTE
  } | rssh "$SCOUT" 'cat > ~/.scout-demo.sh'
}

scout() {   # up (default: create or reattach) | restart | follow | stop
  upload_remote_script
  rssh -t "$SCOUT" "bash ~/.scout-demo.sh ${1:-up}"
}

wait_follower() {   # $1 = UDP port the follower listens on (5005 camera, 5006 video clock)
  echo "Waiting for the follower on the Scout (UDP $1)... press Enter on its command in the Scout window" >&2
  rssh "$SCOUT" "until ss -lun | grep -q ':$1 '; do sleep 0.5; done"
  sleep 1
}

# ======================= Laptop side =======================
pick_cam() {   # sets CAM to N of /dev/videoN
  local nums=() names=() d i
  for d in /sys/class/video4linux/video*; do
    [ -e "$d" ] && [ "$(cat "$d/index")" = 0 ] || continue   # skip metadata nodes
    nums+=("${d##*video}"); names+=("$(cat "$d/name")")
  done
  ((${#nums[@]})) || { echo "No camera found. Plug it in and rerun."; return 1; }
  if ((${#nums[@]} == 1)); then CAM=${nums[0]}; return; fi
  for i in "${!nums[@]}"; do echo "  ${nums[$i]}) /dev/video${nums[$i]}  ${names[$i]}"; done
  read -rp "Which camera (number)? " CAM
}

need_cam() {
  [ -n "${CAM:-}" ] || pick_cam
  [ -e "/dev/video$CAM" ] || { echo "/dev/video$CAM does not exist"; return 1; }
  export CAM
}

video() {
  [ -f "${1:-}" ] || { echo "usage: demo video FILE"; return 1; }
  rm -f "$SOCK"
  run mpv --no-config --pause --keep-open=yes --title=demo-video \
      --input-ipc-server="$SOCK" "$1"
}

track() {   # the preview window is also your camera view: share THIS window, not a separate webcam
  [ -f "$LOCAL_REPO/$STAGE_JSON" ] || { echo "No $STAGE_JSON. Run: $SELF calibrate"; return 1; }
  cd "$LOCAL_REPO"
  wait_follower 5005
  echo "(pose CSV -> scout_pose.csv)" >&2
  run python3 scout_tracking/track_scout.py track --source "$CAM" \
      --calibration "$STAGE_JSON" --preview \
      --udp-host "$HOST" --udp-port 5005 > scout_pose.csv --raw-window
}

sync_bridge() {
  cd "$LOCAL_REPO"
  wait_follower 5006
  until [ -S "$SOCK" ]; do echo "Waiting for mpv..." >&2; sleep 0.5; done
  run python3 scout_tracking/playback_sync.py --ipc "$SOCK" --host "$HOST" \
      --sync-log video-sync.csv --overwrite
}

webcam() {   # plain camera view; only for VISION=0 (the tracker holds the camera otherwise)
  run mpv --no-config --profile=low-latency --untimed --no-audio --title=webcam \
      "av://v4l2:/dev/video$CAM"
}

calibrate() {
  cd "$LOCAL_REPO"
  run python3 scout_tracking/track_scout.py track --source "$CAM" \
      --select-stage --save-calibration "$STAGE_JSON" > /dev/null
}

marker() {
  cd "$LOCAL_REPO"
  run python3 scout_tracking/track_scout.py marker scout-marker.png
}

# Open a kitty window running `demo SUBCOMMAND ARGS...`. When it ends or is interrupted, the window
# stays as a normal shell with that same command already in history (↑ Enter reruns it).
open() {
  local title=$1; shift
  local args rc="$RUNDIR/demo-rc-$title.sh"
  args=$(printf '%q ' "$@"); args=${args% }
  {
    echo '[ -f ~/.bashrc ] && . ~/.bashrc'
    printf 'demo() { %q "$@"; }\n' "$SELF"
    echo 'HISTCONTROL=; unset HISTFILE   # keep your real ~/.bash_history untouched'
    printf 'history -s %q\n' "demo $args"
    printf 'echo %q\n' "↑ Enter reruns: demo $args"
  } > "$rc"
  # `trap : INT` lets Ctrl+C kill the command but not this wrapper, so we fall through to the shell
  kitty --detach --title "$title" \
    bash -c 'trap : INT; "$@"; exec bash --rcfile "$0" -i' "$rc" "$SELF" "$@"
}

launch() {
  local video
  video=$(readlink -f "$1")
  [ -f "$video" ] || { echo "No such video: $1"; exit 1; }
  [ -f "$LOCAL_REPO/scout_tracking/playback_sync.py" ] || { echo "Can't find scout_tracking/ in $LOCAL_REPO (set DEMO_LOCAL_REPO)"; exit 1; }
  if [ "$VISION" = 1 ] && [ ! -f "$LOCAL_REPO/$STAGE_JSON" ]; then
    echo "No $STAGE_JSON yet. Fix the camera in place, then run: $SELF calibrate"; exit 1
  fi
  need_cam
  echo "scout=$SCOUT  plan=$PLAN  vision=$VISION  camera=/dev/video$CAM  sync-timeout=$SYNC_TIMEOUT"
  open scout scout
  open video video "$video"
  if [ "$VISION" = 1 ]; then open track track; else open webcam webcam; fi
  open sync sync
}

usage() { sed -n '2,12p' "$SELF" | sed 's/^# \{0,1\}//'; }

cmd=${1:-}; shift || true
case "$cmd" in
  scout)     scout "${1:-up}" ;;
  video)     video "${1:-}" ;;
  track)     need_cam; track ;;
  sync)      sync_bridge ;;
  webcam)    need_cam; webcam ;;
  calibrate) need_cam; calibrate ;;
  marker)    marker ;;
  stop)      scout stop ;;
  ""|-h|--help|help) usage ;;
  *)         launch "$cmd" ;;
esac