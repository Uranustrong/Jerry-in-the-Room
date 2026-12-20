"""Stream the planar pose of a Scout Mini from a fixed stage camera."""

import argparse
import csv
import json
import math
from pathlib import Path
import socket
import sys
import time
import uuid

import cv2
import numpy as np


def stage_transform(image_corners, width, depth):
    """Map a rectangle at marker height to Task 2 stage coordinates."""
    corners = np.float32(image_corners).reshape(4, 2)
    if not np.isfinite(corners).all() or not cv2.isContourConvex(corners):
        raise ValueError("stage corners must form a convex quadrilateral in perimeter order")
    stage = np.float32([[0, 0], [width, 0], [width, depth], [0, depth]])
    if not np.isfinite(stage).all() or min(stage[2]) <= 0:
        raise ValueError("stage dimensions must be positive and finite")
    transform = cv2.getPerspectiveTransform(corners, stage)
    if np.linalg.matrix_rank(transform) < 3:
        raise ValueError("stage calibration is singular")
    return transform


def marker_pose(corners, image_to_stage):
    # ArUco orders corners from the marker's canonical top-left clockwise.
    points = cv2.perspectiveTransform(corners.reshape(1, 4, 2), image_to_stage)[0].astype(float)
    front = points[:2].mean(axis=0)
    rear = points[2:].mean(axis=0)
    dx, dy = front - rear
    if not np.isfinite(points).all() or math.hypot(dx, dy) <= 1e-6:
        return None
    x, y = (front + rear) / 2
    return float(x), float(y), math.atan2(dy, dx)


def select_stage(cap, width, depth):
    """Click the four stage corners in coordinate order on the live feed."""
    window = "Select stage boundary"
    points = []
    labels = ("(0,0)", f"({width:g},0)", f"({width:g},{depth:g})", f"(0,{depth:g})")
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)

    def click(event, x, y, flags, user_data):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()

    cv2.setMouseCallback(window, click)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise ValueError("could not read calibration frame")
            for index, point in enumerate(points):
                cv2.circle(frame, point, 5, (0, 255, 255), -1)
                cv2.putText(frame, labels[index], point, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            if len(points) > 1:
                cv2.polylines(frame, [np.int32(points)], len(points) == 4, (0, 255, 255), 2)
            label = f"Click {labels[len(points)]}" if len(points) < 4 else "Enter: confirm"
            cv2.putText(frame, label + " | right-click: undo | R: reset | Esc: cancel",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            cv2.imshow(window, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                raise KeyboardInterrupt
            if key == ord("r"):
                points.clear()
            if key in (10, 13) and len(points) == 4:
                try:
                    stage_transform(points, width, depth)
                except ValueError as exc:
                    print(exc, file=sys.stderr)
                    points.clear()
                    continue
                return points, frame.shape[:2]
    finally:
        cv2.destroyWindow(window)


def track(args, dictionary):
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary, params)
    source = int(args.source) if args.source.isdecimal() else args.source
    cap = cv2.VideoCapture(source)
    udp = None
    dropped = 0
    try:
        if not cap.isOpened():
            raise ValueError(f"could not open video source {args.source}")
        if args.select_stage:
            args.stage_corners, shape = select_stage(cap, args.stage_width, args.stage_depth)
            args.preview = True
            if args.save_calibration:
                with args.save_calibration.open("w", encoding="utf-8") as file:
                    json.dump({"corners": args.stage_corners, "stage_width": args.stage_width,
                               "stage_depth": args.stage_depth, "image_shape": list(shape)}, file, indent=2)
        elif args.calibration:
            calibration = json.loads(args.calibration.read_text())
            args.stage_corners = calibration["corners"]
            args.stage_width = float(calibration["stage_width"])
            args.stage_depth = float(calibration["stage_depth"])
            shape = tuple(calibration["image_shape"])
        else:
            shape = None
        image_to_stage = stage_transform(args.stage_corners, args.stage_width, args.stage_depth)
        stage_to_image = np.linalg.inv(image_to_stage)
        if args.udp_host:
            udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            udp.connect((args.udp_host, args.udp_port))
            udp.setblocking(False)
            session_id = uuid.uuid4().hex

        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(["frame", "time_s", "visible", "x_m", "y_m", "yaw_rad"])
        sys.stdout.flush()
        start = time.monotonic()
        frame_number = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                if frame_number == 0 or isinstance(source, int):
                    raise ValueError(f"could not read a frame from {args.source}")
                break
            if shape is not None and frame.shape[:2] != shape:
                raise ValueError("camera resolution differs from the calibrated resolution")
            received_unix_ns = time.time_ns() if udp is not None else None
            elapsed = time.monotonic() - start
            corners, ids, _ = detector.detectMarkers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            matches = np.flatnonzero(ids.ravel() == args.marker_id) if ids is not None else []
            pose = marker_pose(corners[matches[0]], image_to_stage) if len(matches) == 1 else None
            if udp is not None:
                packet = {
                    "version": 1,
                    "session_id": session_id,
                    "seq": frame_number,
                    "received_unix_ns": str(received_unix_ns),
                    "frame_id": "map",
                    "marker_id": args.marker_id,
                    "pose": None if pose is None else dict(zip(("x_m", "y_m", "yaw_rad"), pose)),
                }
                payload = json.dumps(packet, separators=(",", ":"), allow_nan=False).encode("utf-8")
                try:
                    udp.send(payload)
                except OSError as exc:
                    dropped += 1
                    if dropped == 1:
                        print(f"UDP send failed: {exc}", file=sys.stderr)

            coordinates = [f"{value:.6f}" for value in pose] if pose else ["", "", ""]
            writer.writerow([frame_number, f"{elapsed:.6f}", int(pose is not None), *coordinates])
            sys.stdout.flush()
            frame_number += 1
            if args.preview:
                if args.raw_window:
                        cv2.imshow("Camera (raw)", frame.copy())
                outline = np.float32([[[0, 0], [args.stage_width, 0],
                                       [args.stage_width, args.stage_depth], [0, args.stage_depth]]])
                boundary = cv2.perspectiveTransform(outline, stage_to_image)[0].round().astype(np.int32)
                cv2.polylines(frame, [boundary], True, (0, 255, 255), 2)
                target = np.float32([[[args.stage_width / 2, args.stage_depth / 2],
                                      [args.stage_width / 2 + 0.25, args.stage_depth / 2]]])
                center, heading = cv2.perspectiveTransform(target, stage_to_image)[0].round().astype(int)
                cv2.drawMarker(frame, tuple(center), (255, 180, 0), cv2.MARKER_CROSS, 22, 2)
                cv2.arrowedLine(frame, tuple(center), tuple(heading), (255, 180, 0), 2)
                draw_preview(frame, pose, stage_to_image)
                cv2.imshow("SCOUT MINI tracking", frame)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
    finally:
        cap.release()
        if udp is not None:
            udp.close()
        if dropped:
            print(f"UDP local send failures: {dropped}", file=sys.stderr)
        if args.preview:
            cv2.destroyAllWindows()


def draw_preview(frame, pose, stage_to_image):
    label = "Marker lost"
    if pose:
        x, y, yaw = pose
        arrow = np.float32([[[x, y], [x + 0.25 * math.cos(yaw), y + 0.25 * math.sin(yaw)]]])
        start, end = cv2.perspectiveTransform(arrow, stage_to_image)[0].round().astype(int)
        cv2.arrowedLine(frame, tuple(start), tuple(end), (0, 255, 0), 2)
        label = f"x {x:.2f} m  y {y:.2f} m  yaw {math.degrees(yaw):.1f} deg"
    cv2.putText(frame, label, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    marker = commands.add_parser("marker", help="generate a printable ArUco PNG")
    marker.add_argument("output", help="output PNG path")
    stream = commands.add_parser("track", help="stream stage poses as CSV on stdout")
    stream.add_argument("--source", default="0", help="camera index, video file, or stream URL")
    calibration = stream.add_mutually_exclusive_group(required=True)
    calibration.add_argument("--stage-corners", type=float, nargs=8, metavar="PIXEL",
                        help="pixel u,v pairs for stage (0,0), (width,0), (width,depth), (0,depth)")
    calibration.add_argument("--select-stage", action="store_true", help="click the four stage corners")
    calibration.add_argument("--calibration", type=Path, help="load saved stage calibration JSON")
    stream.add_argument("--save-calibration", type=Path, help="save the selected stage calibration")
    stream.add_argument("--stage-width", default=3.0, type=float)
    stream.add_argument("--stage-depth", default=2.0, type=float)
    stream.add_argument("--udp-host", help="SCOUT PC IPv4 address or hostname; enables UDP streaming")
    stream.add_argument("--udp-port", type=int, default=5005, help="destination UDP port (default: 5005)")
    stream.add_argument("--preview", action="store_true")
    stream.add_argument("--raw-window", action="store_true",
                    help="also show an unannotated camera window")
    for command in (marker, stream):
        command.add_argument("--marker-id", default=0, type=int, choices=range(50), metavar="0-49")
    args = parser.parse_args()
    if args.command == "track" and not 1 <= args.udp_port <= 65535:
        stream.error("--udp-port must be between 1 and 65535")
    if args.command == "track" and args.save_calibration and not args.select_stage:
        stream.error("--save-calibration requires --select-stage")
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    try:
        if args.command == "marker":
            image = cv2.aruco.generateImageMarker(dictionary, args.marker_id, 600)
            image = cv2.copyMakeBorder(image, 100, 100, 100, 100, cv2.BORDER_CONSTANT, value=255)
            if not cv2.imwrite(args.output, image):
                raise ValueError(f"could not write marker to {args.output}")
        else:
            track(args, dictionary)
    except (ValueError, OSError, KeyError, TypeError, cv2.error) as exc:
        parser.exit(1, f"{exc}\n")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
