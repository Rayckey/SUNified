"""Registered Wework overhead-camera optics and reset pose, in metres and radians."""

from dataclasses import dataclass
from functools import cache
import json
from pathlib import Path

import numpy as np


BASE_FRAME = "Franka base"


@cache
def rig_calibration():
    """Load the registered numerical calibration shared by the viewer and Home."""
    return json.loads(Path(__file__).with_name("wework_rig.json").read_text())


def _rigid_transform(value, name):
    matrix = np.array(value, dtype=np.float64, copy=True)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-5)):
        raise ValueError(f"{name} must be a finite homogeneous 4x4 transform")
    rotation = matrix[:3, :3]
    if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
            or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-4)):
        raise ValueError(f"{name} must contain a proper rotation")
    return matrix


@dataclass(frozen=True)
class DepthFrame:
    """Rectified optical-Z depth in meters, with intrinsics at this resolution."""

    time_s: float
    depth_m: np.ndarray
    intrinsics: np.ndarray


@dataclass(frozen=True)
class OverheadCalibration:
    resolution: tuple[int, int]
    intrinsics: np.ndarray
    base_from_optical: np.ndarray

    def model_depth(self, live):
        """Sample native rectified Z on the model's pinhole rays without blending surfaces."""
        width, height = self.resolution
        source = np.asarray(live.depth_m)
        native, model = np.asarray(live.intrinsics), self.intrinsics
        if (source.ndim != 2 or native.shape != (3, 3) or not np.isfinite(native).all()
                or native[0, 0] <= 0 or native[1, 1] <= 0):
            raise ValueError("Invalid native depth calibration")
        if source.shape == (height, width) and np.array_equal(native, model):
            return live
        cols = np.rint((np.arange(width) - model[0, 2]) * native[0, 0] / model[0, 0] + native[0, 2]).astype(int)
        rows = np.rint((np.arange(height) - model[1, 2]) * native[1, 1] / model[1, 1] + native[1, 2]).astype(int)
        inside_x = np.flatnonzero((cols >= 0) & (cols < source.shape[1]))
        inside_y = np.flatnonzero((rows >= 0) & (rows < source.shape[0]))
        depth = np.zeros((height, width), dtype=source.dtype)
        depth[np.ix_(inside_y, inside_x)] = source[np.ix_(rows[inside_y], cols[inside_x])]
        return DepthFrame(live.time_s, depth, model)


@cache
def overhead_calibration(serial):
    """Return the model intrinsics and robot-base registration for the matching ZED."""
    camera = rig_calibration()["overhead_camera"]
    if str(serial) != camera["serial"]:
        return None
    fx, fy, cx, cy = camera["intrinsics"]
    return OverheadCalibration(tuple(camera["resolution"]), np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]]),
                               _rigid_transform(camera["base_from_optical"], "base_from_overhead"))
