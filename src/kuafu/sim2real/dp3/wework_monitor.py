"""Loopback dashboard for live Wework cameras, robot-base geometry and manual Home."""

from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import signal
import struct
import threading
from urllib.parse import parse_qs, urlsplit

import numpy as np
from PIL import Image

from kuafu.common.wework_workspace import FRONT_RIGHT_BOUNDS, TABLE_HEIGHT_RANGE
from .wework_cloud import MAX_Z_M, MIN_Z_M, X_BOUNDS_M, Y_BOUNDS_M
from .wework_home import HOME_SPEED_FACTOR, WeworkHome, prepare_franka_runtime
from .wework_inputs import CameraPreview


WORKSPACE = {"x": X_BOUNDS_M, "y": Y_BOUNDS_M, "min_z": MIN_Z_M, "max_z": MAX_Z_M}


def _spawn_area(task):
    return {"bounds_xy": FRONT_RIGHT_BOUNDS, "z": sum(TABLE_HEIGHT_RANGE) / 2,
            "table_z_range": TABLE_HEIGHT_RANGE,
            "split_y": sum(FRONT_RIGHT_BOUNDS[1]) / 2 if task == "pen-cup" else None}


class Monitor:
    def __init__(self, task, feed, *, hardware=None):
        self.feed, self.hardware, self.task = feed, hardware, task
        self.lock = threading.RLock()
        self.views = OrderedDict()
        self.view_id = self.revision = 0
        self.view_key = None
        self.state, self.message = "ready", ""
        self.worker = None
        self.cancel = threading.Event()
        self.stop_failed = False

    def _check_revision(self, revision):
        if revision is not None and revision != self.revision:
            raise ValueError("The dashboard state changed. Refresh the controls.")

    def configure(self, task, *, revision=None):
        with self.lock:
            self._check_revision(revision)
            if task not in ("right-can", "pen-cup"):
                raise ValueError("Unknown Wework task")
            self.task = task
            self.revision += 1

    def status(self):
        with self.lock:
            sample, camera_message = self.feed.read()
            key = (sample.time_s, sample.cloud_time_s, sample.overhead_rgb is not None,
                   sample.wrist_rgb is not None, sample.point_cloud is not None)
            if key != self.view_key:
                self.view_id += 1
                self.view_key = key
                self.views[self.view_id] = sample
                if len(self.views) > 8:
                    self.views.popitem(last=False)
            jaw = self.hardware.last_jaw if self.hardware else None
            cloud = sample.point_cloud
            return dict(state=self.state, revision=self.revision, task=self.task, message=self.message or camera_message,
                        can_home=self.hardware is not None and not self.stop_failed and not (self.worker and self.worker.is_alive()),
                        can_stop=self.state == "homing" or self.stop_failed, motion_enabled=self.hardware is not None,
                        robot_ip=self.hardware.robot_ip if self.hardware else None, home_speed_factor=HOME_SPEED_FACTOR,
                        gripper_openness=float(jaw) if jaw is not None and np.isfinite(jaw) else None,
                        view_id=self.view_id, point_count=0 if cloud is None else len(cloud),
                        workspace=WORKSPACE, spawn_area=_spawn_area(self.task), cloud_frame=sample.cloud_frame,
                        depth_source=sample.depth_source, depth_rates_hz=sample.depth_rates_hz,
                        cloud_id=sample.cloud_time_s, overhead_spawn_uv=sample.overhead_spawn_uv,
                        overhead_available=sample.overhead_rgb is not None, wrist_available=sample.wrist_rgb is not None,
                        cloud_available=cloud is not None)

    def home(self, *, revision=None):
        with self.lock:
            self._check_revision(revision)
            if self.hardware is None:
                raise ValueError("Start the dashboard with --enable-home to use Home")
            if self.stop_failed:
                raise ValueError("Retry Stop to finish the previous Home")
            if self.state == "homing":
                return
            if self.worker and self.worker.is_alive():
                raise ValueError("The previous Home is releasing the controller")
            self.revision += 1
            self.state, self.message = "homing", "Returning to the simulation start pose at up to 0.3× speed."
            self.cancel = threading.Event()
            self.worker = threading.Thread(target=self._return_home, args=(self.cancel,), name="wework-home")
            self.worker.start()

    def _release(self):
        try:
            self.hardware.stop()
        except Exception as exc:
            self.stop_failed = True
            self.state, self.message = "error", f"Controller stop failed: {exc}"
            raise
        self.stop_failed = False

    def _return_home(self, cancel):
        try:
            self.hardware.open()
            with self.lock:
                if cancel.is_set():
                    return
                self.hardware.start_home()
            while not cancel.wait(.03):
                if self.hardware.goal_reached():
                    break
            with self.lock:
                if cancel.is_set():
                    return
                self.message = "Arm at the simulation start pose. Opening the Robotiq gripper."
            self.hardware.connect_gripper()
            while not cancel.wait(.03):
                with self.lock:
                    if cancel.is_set():
                        return
                    if self.hardware.poll_home_gripper():
                        self._release()
                        self.state, self.message = "homed", "Home reached. The gripper is open."
                        self.revision += 1
                        return
        except Exception as exc:
            with self.lock:
                if not cancel.is_set() and not self.stop_failed:
                    self.state, self.message = "error", f"Home failed. {exc}"
                    self.revision += 1
                    self._release()
        finally:
            # Stop can win before open() acquires the device. Release that late connection too.
            with self.lock:
                if cancel.is_set() and not self.stop_failed:
                    self._release()

    def stop(self):
        with self.lock:
            if self.state == "homing" or self.stop_failed:
                self.cancel.set()
                self.revision += 1
                self._release()
                self.state, self.message = "stopped", "Home stopped."

    def close(self):
        try:
            self.stop()
        finally:
            if self.worker:
                self.worker.join()
            self.feed.close()


def _handler(monitor):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def reply(self, code, data, mime="application/json"):
            payload = json.dumps(data, allow_nan=False).encode() if mime == "application/json" else data
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            try:
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def allowed_host(self):
            port = self.server.server_port
            return self.headers.get("Host") in {f"localhost:{port}", f"127.0.0.1:{port}"}

        def do_GET(self):
            if not self.allowed_host():
                return self.reply(403, {"error": "Use the workstation localhost address"})
            parsed = urlsplit(self.path)
            if parsed.path == "/":
                return self.reply(200, Path(__file__).with_name("wework_monitor.html").read_bytes(), "text/html; charset=utf-8")
            if parsed.path == "/api/status":
                return self.reply(200, monitor.status())
            if parsed.path not in {"/api/cloud", "/api/cloud.bin", "/camera/overhead.jpg", "/camera/wrist.jpg"}:
                return self.reply(404, {"error": "Unknown endpoint"})
            with monitor.lock:
                try:
                    view_id = int(parse_qs(parsed.query).get("v", [monitor.view_id])[0])
                except ValueError:
                    return self.reply(400, {"error": "Invalid view ID"})
                expired = view_id not in monitor.views
                view = monitor.views.get(view_id)
                task = monitor.task
            if parsed.path == "/api/cloud.bin":
                # Count, little-endian float32 XYZ, then optional RGB8 triples in matching order.
                if expired:
                    return self.reply(404, {"error": "The requested camera frame has expired"})
                if view is None or view.point_cloud is None:
                    return self.reply(200, struct.pack("<I", 0), "application/octet-stream")
                xyz = view.point_cloud
                colors = view.point_colors.tobytes() if view.point_colors is not None else b""
                return self.reply(200, struct.pack("<I", len(xyz)) + xyz.astype("<f4", copy=False).tobytes() + colors,
                                  "application/octet-stream")
            if parsed.path == "/api/cloud":
                points = [] if view is None or view.point_cloud is None else view.point_cloud.tolist()
                return self.reply(200, {"view_id": view_id, "points": points, "units": "m",
                                        "workspace": WORKSPACE, "spawn_area": _spawn_area(task),
                                        "depth_source": view.depth_source if points else "",
                                        "coordinate_frame": "franka_base" if points else None,
                                        "origin": [0, 0, 0] if points else None})
            rgb = None if view is None else (view.overhead_rgb if parsed.path == "/camera/overhead.jpg" else view.wrist_rgb)
            if rgb is None:
                return self.reply(404, {"error": "Camera frame unavailable"})
            image = Image.fromarray(rgb)
            image.thumbnail((960, 540))
            output = io.BytesIO()
            image.save(output, "JPEG", quality=82)
            return self.reply(200, output.getvalue(), "image/jpeg")

        def do_POST(self):
            origin = self.headers.get("Origin")
            if not self.allowed_host() or (origin and origin != "http://" + self.headers["Host"]):
                return self.reply(403, {"error": "Use the local deployment console"})
            if self.headers.get_content_type() != "application/json":
                return self.reply(415, {"error": "Expected application/json"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 <= length <= 2048:
                    return self.reply(413, {"error": "Invalid command size"})
                data = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(data, dict):
                    raise ValueError("Expected a JSON object")
                if self.path == "/api/config":
                    monitor.configure(data.get("task"), revision=data.get("revision"))
                elif self.path == "/api/home":
                    monitor.home(revision=data.get("revision"))
                elif self.path == "/api/stop":
                    monitor.stop()
                else:
                    return self.reply(404, {"error": "Unknown control"})
                self.reply(200, monitor.status())
            except (KeyError, ValueError) as exc:
                self.reply(409, {"error": str(exc)})
            except Exception as exc:
                self.reply(500, {"error": str(exc)})
    return Handler


def serve(args):
    """Serve only on loopback. Device connections for Home begin on a button press."""
    hw = None
    if args.enable_home:
        if not args.robot_ip or not args.arm_urdf:
            raise ValueError("--enable-home requires --robot-ip and --arm-urdf from that controller")
        prepare_franka_runtime()
        hw = WeworkHome(args.robot_ip, args.gripper_host or args.camera_host, args.arm_urdf)
    feed = CameraPreview(args.camera_host, args.zed_serial, args.d405_serial)
    monitor = Monitor(args.task, feed, hardware=hw)
    previous = signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        with ThreadingHTTPServer(("127.0.0.1", args.port), _handler(monitor)) as server:
            print(f"Wework dashboard http://127.0.0.1:{server.server_port}/", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            monitor.close()
        finally:
            signal.signal(signal.SIGTERM, previous)
