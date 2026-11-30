"""Live RGB and overhead depth capture for the Wework bench."""

from collections import deque
from contextlib import closing
from dataclasses import dataclass
from functools import partial
import threading
import time

import numpy as np

from .wework import BASE_FRAME, DepthFrame, overhead_calibration
from .wework_envora import camera_frames
from .wework_view import workspace_depth


@dataclass(frozen=True)
class RigSample:
    time_s: float
    overhead_rgb: np.ndarray | None
    wrist_rgb: np.ndarray | None
    point_cloud: np.ndarray | None
    cloud_frame: str = BASE_FRAME
    point_colors: np.ndarray | None = None
    cloud_time_s: float | None = None
    overhead_spawn_uv: list | None = None
    depth_source: str = "Overhead ZED depth"
    depth_rates_hz: dict[str, float] | None = None


def _rgb(value):
    rgb = np.asarray(value)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) == 0:
        raise ValueError("Expected an HxWx3 uint8 RGB camera image")
    return rgb


class CameraPreview:
    """Stream independent overhead and wrist views from the camera gateway."""

    def __init__(self, camera_host, overhead_serial=None, wrist_serial=None):
        self.depth_arrivals = {name: deque(maxlen=90) for name in ("overhead", "wrist")}
        self.images = {}
        self.base_cloud = None
        self.spawn_uv = None
        self.messages = {}
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.threads = []
        for name, serial in (("overhead", overhead_serial), ("wrist", wrist_serial)):
            capture = partial(camera_frames, camera_host, name, stop=self.stop_event)
            thread = threading.Thread(target=self._run, args=(name, capture, serial), name=f"wework-{name}", daemon=True)
            self.threads.append(thread)
            thread.start()

    def _run(self, name, capture, serial):
        while not self.stop_event.is_set():
            try:
                next_preview = 0.
                with closing(capture(serial)) as frames:
                    previous_projection = None
                    for rgb, depth_m, k, camera_serial, projection in frames:
                        if self.stop_event.is_set():
                            return
                        now = time.monotonic()
                        # The gateway can produce several color frames for one depth map.
                        if depth_m is not None:
                            with self.lock:
                                self.depth_arrivals[name].append(now)
                        new_depth = name == "overhead" and depth_m is not None
                        if now < next_preview and not new_depth:
                            continue
                        next_preview = now + 0.1
                        cloud = colors = None
                        calibration = overhead_calibration(str(camera_serial)) if name == "overhead" else None
                        mount = calibration.base_from_optical if calibration is not None else None
                        if new_depth and mount is not None:
                            try:
                                frame = DepthFrame(now, depth_m, k)
                                if calibration is not None:
                                    frame = calibration.model_depth(frame)
                                xyz, colors = workspace_depth(frame, mount, projection=projection, rgb=rgb,
                                                              filter_speckles=True)
                                cloud = xyz if len(xyz) else None
                            except ValueError:
                                pass
                        with self.lock:
                            self.images[name] = (now, _rgb(rgb))
                            if new_depth:
                                self.base_cloud = (now, cloud, colors) if cloud is not None else None
                            if name == "overhead" and projection is not previous_projection:
                                self.spawn_uv = projection.spawn_outline(mount) if projection and mount is not None else None
                                previous_projection = projection
                            if name == "overhead" and mount is None:
                                self.messages[name] = f"Missing robot-base calibration for ZED {camera_serial}."
                            else:
                                self.messages.pop(name, None)
            except Exception as exc:
                with self.lock:
                    self.images.pop(name, None)
                    self.depth_arrivals[name].clear()
                    if name == "overhead":
                        self.base_cloud = None
                        self.spawn_uv = None
                    self.messages[name] = f"{name.title()} camera – {exc}"
            self.stop_event.wait(3)

    def read(self):
        with self.lock:
            now = time.monotonic()
            fresh = {k: v for k, v in self.images.items() if now - v[0] < (4 if k == "overhead" else 1)}
            stamp = max((v[0] for v in fresh.values()), default=0.)
            cloud_time, cloud, colors = (self.base_cloud if self.base_cloud and now - self.base_cloud[0] < 4
                                         else (None, None, None))
            rates = {}
            for name, arrivals in self.depth_arrivals.items():
                recent = [stamp for stamp in arrivals if now - stamp < 5]
                if len(recent) >= 2 and now - recent[-1] < (4 if name == "overhead" else 1):
                    rates[name] = round((len(recent) - 1) / (recent[-1] - recent[0]), 1)
            sample = RigSample(stamp, fresh.get("overhead", (0, None))[1],
                               fresh.get("wrist", (0, None))[1], cloud, BASE_FRAME if cloud is not None else "",
                               colors, cloud_time, self.spawn_uv if "overhead" in fresh else None,
                               depth_source="Overhead ZED depth", depth_rates_hz=rates)
            details = " · ".join(self.messages.values())
        message = ("Live camera feed."
                   if fresh else "Waiting for live camera frames.")
        return sample, message + (" " + details if details else "")

    def close(self):
        self.stop_event.set()
        for thread in self.threads:
            thread.join(timeout=2)
