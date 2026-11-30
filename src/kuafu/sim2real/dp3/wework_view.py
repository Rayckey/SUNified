"""Geometry for the deployment viewer, expressed in metres in the Franka base frame."""

from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter1d, minimum_filter1d
from scipy.spatial import cKDTree

from kuafu.common.wework_workspace import FRONT_RIGHT_BOUNDS, TABLE_HEIGHT_RANGE
from .wework_cloud import LIVE_TABLE, depth_points, sample_indices, transform_points, workspace_mask


def workspace_depth(frame, base_from_camera, *, projection=None, rgb=None, table=LIVE_TABLE, filter_speckles=False,
                    sample=True):
    """Register and crop all depth, including RGB visibility, before the display sample."""
    xyz, optical = depth_points(frame, base_from_camera)
    keep = workspace_mask(xyz, table)
    xyz = xyz[keep]
    origin = np.asarray(base_from_camera)[:3, 3]
    colors = None
    if projection is not None:
        table_rays = None
        if filter_speckles and table is not None:
            table_rays = table.intersects_rays(origin, xyz)
        xyz, colors = projection.colorize(xyz, optical[keep], rgb, table_rays=table_rays)
    if filter_speckles and len(xyz):
        tree = cKDTree(xyz)
        distances, _ = tree.query(xyz, k=[4], distance_upper_bound=.003)
        supported = np.isfinite(distances[:, 0])
        if table is not None and projection is not None:
            # High-contrast edges of a flat mat can still produce small elevated streaks.
            x, y, z = xyz.T
            elevated = supported & (z > table.height(x, y) + .025) & table.intersects_rays(origin, xyz)
            counts = tree.query_ball_point(xyz[elevated], .018, return_length=True)
            supported[elevated] = counts >= 48
        xyz = xyz[supported]
        if colors is not None:
            colors = colors[supported]
    if not sample:
        return xyz, colors
    # Fixed seed gives a stationary view a repeatable selection of camera pixels.
    picks = sample_indices(len(xyz), np.random.default_rng(0))
    return xyz[picks], colors[picks] if colors is not None else None


@dataclass(frozen=True, eq=False)
class ColorProjection:
    """Map points in the depth optical frame to the corresponding RGB sensor pixels."""

    width: int
    height: int
    intrinsics: np.ndarray
    rotation: np.ndarray | None = None
    translation: np.ndarray | None = None
    distortion: np.ndarray | None = None

    def pixels(self, optical):
        if self.rotation is not None:
            optical = optical @ self.rotation.T + self.translation
        depth = optical[:, 2, None]
        xy = np.full((len(optical), 2), np.nan, dtype=float)
        np.divide(optical[:, :2], depth, out=xy, where=depth > 0)
        if self.distortion is not None:
            # The Envora ZED publishes the eight OpenCV rational distortion coefficients.
            x, y = xy.T
            k1, k2, p1, p2, k3, k4, k5, k6 = self.distortion
            r2 = x*x + y*y
            radial = (1 + r2*(k1 + r2*(k2 + r2*k3))) / (1 + r2*(k4 + r2*(k5 + r2*k6)))
            xy = np.column_stack((x*radial + 2*p1*x*y + p2*(r2 + 2*x*x),
                                  y*radial + p1*(r2 + 2*y*y) + 2*p2*x*y))
        return xy * self.intrinsics.diagonal()[:2] + self.intrinsics[:2, 2]

    def colorize(self, xyz, optical, rgb, *, table_rays=None):
        if rgb.shape[:2] != (self.height, self.width):
            raise ValueError("Color image dimensions differ from its calibration")
        uv = self.pixels(optical)
        visible = np.isfinite(uv).all(axis=1) & (uv >= 0).all(axis=1) & (uv <= (self.width-1, self.height-1)).all(axis=1)
        indices = np.flatnonzero(visible)
        u, v = np.rint(uv[indices]).astype(np.intp).T
        if table_rays is not None and table_rays[indices].any():
            # Stereo needs contrast across an image row to resolve distance on the blank bench.
            width = min(480, self.width)
            height = max(1, round(self.height * width / self.width))
            gray = np.asarray(Image.fromarray(rgb).convert("L").resize((width, height), Image.Resampling.BOX))
            contrast = maximum_filter1d(gray, 7, axis=1) - minimum_filter1d(gray, 7, axis=1)
            col = ((u + .5) * width / self.width).astype(np.intp)
            row = ((v + .5) * height / self.height).astype(np.intp)
            keep = ~table_rays[indices] | (contrast[row, col] >= 18)
            indices, u, v = indices[keep], u[keep], v[keep]
        return xyz[indices], rgb[v, u]

    def spawn_outline(self, base_from_depth):
        """Return normalized RGB coordinates of the simulation footprint and its lateral divider."""
        (x0, x1), (y0, y1) = FRONT_RIGHT_BOUNDS
        mid, z = (y0 + y1) / 2, sum(TABLE_HEIGHT_RANGE) / 2
        base = [[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z], [x0, mid, z], [x1, mid, z]]
        optical = transform_points(base, np.linalg.inv(base_from_depth))
        if np.any(optical[:, 2] <= 0):
            return None
        uv = (self.pixels(optical) + .5) / (self.width, self.height)
        return uv.tolist() if np.isfinite(uv).all() else None
