"""Workspace selection in Franka base metres for Wework deployment."""

from dataclasses import dataclass

import numpy as np


NUM_POINTS = 4096
X_BOUNDS_M = (0.2, 0.8)
Y_BOUNDS_M = (-0.5, 0.2)
MIN_Z_M = 0.0
MAX_Z_M = 0.4


@dataclass(frozen=True)
class TableSurface:
    """Height z = ax + by + c over a counterclockwise convex XY footprint."""

    plane: tuple[float, float, float]
    margin_m: float
    footprint: tuple[tuple[float, float], ...]

    def contains_xy(self, x, y):
        inside = np.ones(x.shape, dtype=bool)
        for (x0, y0), (x1, y1) in zip(self.footprint, self.footprint[1:] + self.footprint[:1]):
            inside &= (x1 - x0) * (y - y0) >= (y1 - y0) * (x - x0)
        return inside

    def height(self, x, y):
        a, b, c = self.plane
        return a * x + b * y + c

    def at_or_below(self, x, y, z):
        return (z <= self.height(x, y) + self.margin_m) & self.contains_xy(x, y)

    def intersects_rays(self, origin, points):
        """Identify camera sightlines crossing the measured tabletop footprint."""
        a, b, c = self.plane
        dx, dy, dz = (points - origin).T
        denominator = dz - a * dx - b * dy
        t = np.full_like(denominator, -1.)
        np.divide(a * origin[0] + b * origin[1] + c - origin[2], denominator,
                  out=t, where=np.abs(denominator) > 1e-8)
        return (t > 0) & self.contains_xy(origin[0] + t * dx, origin[1] + t * dy)


# Fit to eight tabletop fasteners in 12 ZED exposures on the Wework bench.
# The polygon follows the visible tabletop perimeter. The margin covers the
# 95th percentile absolute depth residual at the fasteners (8.4 mm).
LIVE_TABLE = TableSurface((0.00900, -0.01661, -0.00861), 0.009,
                          ((0.147, 0.283), (0.265, -0.924), (0.989, -0.962),
                           (1.031, 0.762), (0.650, 0.800)))


def transform_points(points, reference_from_camera):
    """Transform optical XYZ rows into the reference frame, retaining metric float32 values."""
    pose = np.asarray(reference_from_camera, dtype=np.float32)
    return np.asarray(points, dtype=np.float32) @ pose[:3, :3].T + pose[:3, 3]


def workspace_mask(points, table):
    """Apply the XYZ limits and any observed tabletop in base coordinates."""
    x, y, z = points.T
    keep = ((x >= X_BOUNDS_M[0]) & (x <= X_BOUNDS_M[1]) & (y >= Y_BOUNDS_M[0])
            & (y <= Y_BOUNDS_M[1]) & (z >= MIN_Z_M) & (z <= MAX_Z_M))
    if table is not None:
        keep &= ~table.at_or_below(x, y, z)
    return keep


def depth_points(frame, reference_from_camera):
    """Return all valid depth pixels as registered XYZ and matching optical XYZ."""
    depth = np.asarray(frame.depth_m, dtype=np.float32)
    k = np.asarray(frame.intrinsics, dtype=np.float32)
    if (depth.ndim != 2 or k.shape != (3, 3) or not np.isfinite(k).all()
            or k[0, 0] <= 0 or k[1, 1] <= 0):
        raise ValueError("Expected HxW depth and calibrated pinhole intrinsics")
    rows, cols = np.nonzero(np.isfinite(depth) & (depth > 0))
    if not len(rows):
        raise ValueError("Each Wework camera must contribute valid metric depth")
    z = depth[rows, cols]
    optical = np.column_stack(((cols.astype(np.float32) - k[0, 2]) * z / k[0, 0],
                               (rows.astype(np.float32) - k[1, 2]) * z / k[1, 1], z))
    return transform_points(optical, reference_from_camera), optical


def sample_indices(count, rng):
    """Select up to 4,096 distinct surviving points for display."""
    if count > NUM_POINTS:
        return rng.choice(count, NUM_POINTS, replace=False)
    return np.arange(count)
