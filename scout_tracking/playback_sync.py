"""Broadcast mpv playback state over UDP or receive it on the SCOUT PC."""

import argparse
import csv
from dataclasses import dataclass
import json
import math
import socket
import time
import uuid
from contextlib import contextmanager


@contextmanager
def sync_log(path, columns, *, overwrite=False):
    if path is None:
        yield None
        return
    try:
        file = open(path, "w" if overwrite else "x", newline="", encoding="utf-8", buffering=1)
    except FileExistsError as exc:
        raise ValueError(f"Sync log already exists: {path}. Use --overwrite to replace it.") from exc
    with file:
        writer = csv.writer(file)
        writer.writerow(columns)
        yield writer


@dataclass(frozen=True)
class Playback:
    session: str
    seq: int
    position: float
    state: str

    @classmethod
    def decode(cls, payload):
        data = json.loads(payload)
        if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1:
            raise ValueError("unsupported playback packet")
        session, seq, position, state = (data.get(key) for key in ("session", "seq", "position_s", "state"))
        if (not isinstance(session, str) or len(session) != 32
                or any(char not in "0123456789abcdef" for char in session)
                or type(seq) is not int or seq < 0
                or type(position) not in (float, int) or not 0 <= position < math.inf
                or state not in ("waiting", "playing", "paused", "ended", "invalid")):
            raise ValueError("invalid playback packet")
        return cls(session, seq, float(position), state)


class PlaybackReceiver:
    def __init__(self, host, port):
        self.host = socket.gethostbyname(host)
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.socket.bind(("0.0.0.0", port))
            self.socket.setblocking(False)
        except OSError:
            self.socket.close()
            raise
        self.latest = None
        self.received_at = None
        self.received_unix_ns = None
        self.fault = None

    def poll(self, now, armed, timeout):
        for _ in range(64):
            try:
                payload, peer = self.socket.recvfrom(1024)
            except BlockingIOError:
                return
            if peer[0] != self.host:
                continue
            try:
                packet = Playback.decode(payload)
            except (ValueError, RecursionError):
                continue
            previous = self.latest
            if previous is not None and packet.session == previous.session:
                if packet.seq <= previous.seq:
                    continue
                delta = packet.position - previous.position
                if armed and (delta < -0.01 or delta > timeout + 0.15):
                    self.fault = "video position jumped"
            elif armed:
                self.fault = "playback sender restarted"
            if armed and packet.state == "invalid":
                self.fault = "playback seek or speed change detected"
            self.latest, self.received_at = packet, now
            self.received_unix_ns = time.time_ns()

    def close(self):
        self.socket.close()


def mpv_packets(ipc):
    properties = ("time-pos", "pause", "paused-for-cache", "eof-reached", "speed")
    requests = b"".join(
        (json.dumps({"command": ["get_property", name], "request_id": index}) + "\n").encode()
        for index, name in enumerate(properties, start=1)
    )
    session = uuid.uuid4().hex
    position = 0.0
    invalid = False
    with ipc.makefile("rb") as replies:
        seq = 0
        while True:
            start = time.monotonic()
            ipc.sendall(requests)
            values = {}
            while len(values) < len(properties):
                line = replies.readline()
                if not line:
                    return
                message = json.loads(line)
                if message.get("event") == "seek":
                    invalid = True
                index = message.get("request_id", 0)
                if 1 <= index <= len(properties):
                    values[properties[index - 1]] = message.get("data")
            current = values["time-pos"]
            invalid = invalid or values["speed"] not in (None, 1)
            has_position = isinstance(current, (float, int)) and math.isfinite(current)
            if has_position:
                position = max(0.0, current)
            if invalid:
                state = "invalid"
            elif values["eof-reached"]:
                state = "ended"
            elif not has_position:
                state = "waiting"
            elif values["pause"] is not False or values["paused-for-cache"]:
                state = "paused"
            else:
                state = "playing"
            yield json.dumps({"version": 1, "session": session, "seq": seq,
                              "position_s": position, "state": state}).encode("utf-8")
            seq += 1
            time.sleep(max(0, 0.04 - (time.monotonic() - start)))


def port_number(value):
    port = int(value)
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be between 1 and 65535")
    return port


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ipc", required=True, help="local mpv Unix socket")
    parser.add_argument("--host", required=True, help="SCOUT PC IPv4 address or hostname")
    parser.add_argument("--port", type=port_number, default=5006)
    parser.add_argument("--sync-log", help="CSV file for transmitted video samples")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing sync CSV")
    args = parser.parse_args()
    if args.overwrite and not args.sync_log:
        parser.error("--overwrite requires --sync-log")
    try:
        destination = (socket.gethostbyname(args.host), args.port)
        columns = ("session", "seq", "video_time_s", "video_state", "send_unix_ns")
        with (sync_log(args.sync_log, columns, overwrite=args.overwrite) as log,
              socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as ipc,
              socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp):
            ipc.settimeout(0.25)
            ipc.connect(args.ipc)
            for payload in mpv_packets(ipc):
                sent_ns = time.time_ns()
                udp.sendto(payload, destination)
                if log is not None:
                    packet = Playback.decode(payload)
                    log.writerow((packet.session, packet.seq, packet.position, packet.state, sent_ns))
    except KeyboardInterrupt:
        return 0
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Playback stream stopped: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
