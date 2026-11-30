"""Receive camera-only previews from the Envora workstation's TCP/GDP service."""

import json
import re
import select
import socket
import time

import numpy as np

from .wework_view import ColorProjection

PROFILES = {"overhead": "zed2i-rgbd/2208x1242@15", "wrist": "d405-rgbd/1280x720@30"}


def _subscribe(control, profile, stop):
    control.sendall(f"{profile} tcp".encode("ascii"))
    deadline = time.monotonic() + 30
    response = bytearray()
    while not stop.is_set():
        if time.monotonic() >= deadline:
            raise TimeoutError("Timed out starting the Envora camera")
        if not select.select([control], [], [], 0.2)[0]:
            continue
        chunk = control.recv(4096)
        if not chunk:
            raise ConnectionError("Camera gateway closed the subscription")
        response.extend(chunk)
        if len(response) > 16384:
            raise ValueError("Camera subscription reply is too large")
        lines = response.split(b"\n")
        if len(lines) >= 2 and not lines[0].startswith(b"OK "):
            raise RuntimeError(lines[0].decode(errors="replace").removeprefix("ERROR ").strip())
        if len(lines) >= 3:
            if not lines[1].startswith(b"METADATA "):
                raise ValueError("Camera gateway omitted the stream metadata")
            return lines[0].decode(), json.loads(lines[1][9:])
    raise InterruptedError("Camera subscription closed")


def _ports(reply, depth):
    # Only read port numbers from the gateway. Build the actual pipeline locally.
    ports = {}
    for branch in reply.split("tcpclientsrc ")[1:]:
        source = re.search(r"\bport=(\d+)\b", branch.partition("!")[0])
        sink = re.search(r"\bappsink name=(rgb|depth)\b", branch)
        if not source or not sink:
            raise ValueError("Invalid camera stream description")
        port, name = int(source[1]), sink[1]
        if not 0 < port < 65536 or name in ports:
            raise ValueError("Invalid camera stream port")
        ports[name] = port
    if ports.keys() != ({"rgb", "depth"} if depth else {"rgb"}):
        raise ValueError("Camera gateway did not supply the requested streams")
    return ports


def _pipeline(gst, host, ports):
    branches = []
    for name in ports:
        convert = ("videoconvert ! video/x-raw,format=RGB" if name == "rgb"
                   else "video/x-raw,format=GRAY16_LE")
        branches.append(
            f"tcpclientsrc name=source_{name} timeout=4 ! gdpdepay ! "
            f"queue max-size-buffers=1 leaky=downstream ! {convert} ! "
            f"appsink name={name} max-buffers=1 drop=true sync=false async=false"
        )
    pipeline = gst.parse_launch(" ".join(branches))
    for name, port in ports.items():
        source = pipeline.get_by_name(f"source_{name}")
        source.set_property("host", host)
        source.set_property("port", port)
    return pipeline


def _image(gst, sink, info, depth, control, stop, *, wait=True):
    deadline = time.monotonic() + 4
    while not stop.is_set():
        if select.select([control], [], [], 0)[0]:
            raise ConnectionError("Camera gateway ended the subscription")
        sample = sink.emit("try-pull-sample", gst.SECOND // 5 if wait else 0)
        if sample is not None:
            break
        if sink.get_property("eos") or time.monotonic() >= deadline:
            raise TimeoutError("Camera stream stopped delivering frames")
        if not wait:
            return None
    else:
        raise InterruptedError("Camera subscription closed")
    caps = sample.get_caps().get_structure(0)
    height, width = info["height"], info["width"]
    shape = (height, width) if depth else (height, width, 3)
    dtype = np.dtype("<u2") if depth else np.dtype("uint8")
    buf = sample.get_buffer()
    if ((caps.get_value("height"), caps.get_value("width")) != (height, width)
            or buf.get_size() != np.prod(shape) * dtype.itemsize
            or buf.get_flags() & (gst.BufferFlags.CORRUPTED | gst.BufferFlags.GAP)):
        raise ValueError("Incomplete camera frame")
    return np.frombuffer(buf.extract_dup(0, buf.get_size()), dtype).reshape(shape)


def _metric_depth(raw, scale):
    """Convert the gateway's unsigned depth image to optical metres."""
    depth = raw * scale
    depth[raw == np.iinfo(raw.dtype).max] = 0
    return depth


def _zed_metric_depth(raw, scale):
    """Remove horizontal streaks in the gateway's rectified ZED depth image."""
    height, width = raw.shape
    invalid = np.iinfo(raw.dtype).max
    depth = _metric_depth(raw, scale)

    # On the white bench the gateway repeats one depth across hundreds of columns,
    # including disjoint parts of the same row. These form a dense sheet in 3D.
    changes = np.empty(raw.shape, dtype=bool)
    changes[:, 0] = True
    np.not_equal(raw[:, 1:], raw[:, :-1], out=changes[:, 1:])
    starts = np.flatnonzero(changes)
    values = raw.ravel()[starts]
    lengths = np.diff(starts, append=raw.size)
    long_runs = (lengths >= max(32, width // 20)) & (values > 0) & (values < invalid)
    row_values = np.column_stack((starts[long_runs] // width, values[long_runs]))

    offset = max(1, height // 48)
    level_tolerance = round(.002 / float(scale))
    flat_tolerance = round(.001 / float(scale))
    signed = raw.astype(np.int32)
    for row, value in np.unique(row_values, axis=0):
        # The repeated level can drift by 2 mm at the ends of a streak.
        matches = np.abs(signed[row] - value) <= level_tolerance
        # A flat face measured at the same depth above and below is still valid.
        above = signed[max(0, row - offset)]
        below = signed[min(height - 1, row + offset)]
        confirmed = (np.abs(above - value) <= flat_tolerance) & (np.abs(below - value) <= flat_tolerance)
        depth[row, matches & ~confirmed] = 0
    return depth


def camera_frames(host, name, serial, stop):
    """Yield RGB, newly received optical depth, its intrinsics and the physical serial."""
    try:
        import gi
        gi.require_version("Gst", "1.0")
        from gi.repository import Gst
    except (ImportError, ValueError) as exc:
        raise RuntimeError("Envora camera capture requires the GStreamer Python bindings") from exc

    Gst.init(None)
    profile = PROFILES[name]
    with socket.create_connection((host, 5001), timeout=2) as control:
        reply, meta = _subscribe(control, profile, stop)
        if serial is not None and str(meta["serial"]) != str(serial):
            raise ValueError(f"Unexpected {name} camera serial {meta['serial']}")
        ports = _ports(reply, depth="-rgbd/" in profile)
        depth_info = meta.get("depth") if "depth" in ports else None
        k = scale = projection = None
        if "depth" in ports:
            if not depth_info or any(depth_info.get("coeffs", [])):
                raise ValueError("Expected rectified camera depth")
            k = np.array([[depth_info["fx"], 0, depth_info["cx"]],
                          [0, depth_info["fy"], depth_info["cy"]], [0, 0, 1]])
            scale = np.float32(meta["depth_scale"])
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError("Invalid camera depth scale")
            color = meta["color"]
            extr = meta.get("depth_to_color")
            if (extr and color.get("distortion_model") == "opencv_rational" and len(color.get("coeffs", ())) == 8
                    and len(extr.get("rotation", ())) == 9 and len(extr.get("translation", ())) == 3):
                color_k = np.array([[color["fx"], 0., color["cx"]], [0., color["fy"], color["cy"]], [0., 0., 1.]])
                projection = ColorProjection(color["width"], color["height"], color_k,
                                             np.asarray(extr["rotation"]).reshape(3, 3),
                                             np.asarray(extr["translation"], dtype=float), np.asarray(color["coeffs"]))

        pipeline = _pipeline(Gst, host, ports)
        try:
            if pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
                raise ConnectionError("Could not start the camera receiver")
            rgb_sink, depth_sink = pipeline.get_by_name("rgb"), pipeline.get_by_name("depth")
            while not stop.is_set():
                rgb = _image(Gst, rgb_sink, meta["color"], False, control, stop)
                depth_m = None
                if depth_sink is not None:
                    raw = _image(Gst, depth_sink, depth_info, True, control, stop, wait=False)
                    if raw is not None:
                        depth_m = _zed_metric_depth(raw, scale) if name == "overhead" else _metric_depth(raw, scale)
                yield rgb, depth_m, k, str(meta["serial"]), projection
        finally:
            pipeline.set_state(Gst.State.NULL)
