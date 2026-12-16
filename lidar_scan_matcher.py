"""
Northeastern University
EECE 5550 - Mobile Robotics

lidar_scan_matcher.py

2D LiDAR scan matching for the ESKF.

Pipeline per velodyne_sync scan:
    1. Range filter (drop the robot itself and far, sparse returns).
    2. Ground removal: the ground is the densest z level in the scan, so we
       take the z histogram mode as the ground height and keep points that
       sit between GROUND_CLEARANCE and MAX_HEIGHT away from it. This does
       not depend on whether the body frame is z-up or z-down.
    3. Flatten to (x, y) and voxel-downsample.
    4. Point-to-point ICP against a keyframe scan, seeded with the relative
       pose predicted by the filter.

SE(2) poses are arrays [x, y, yaw]. compose(a, b) means "apply b, then a",
i.e. the pose b expressed in frame a.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


# ------------------------------------------------------------------
# SE(2) helpers
# ------------------------------------------------------------------

def se2_compose(a, b) -> np.ndarray:
    ax, ay, at = a
    bx, by, bt = b
    c, s = math.cos(at), math.sin(at)
    return np.array([ax + c * bx - s * by, ay + s * bx + c * by, wrap_angle(at + bt)])


def se2_inverse(a) -> np.ndarray:
    x, y, t = a
    c, s = math.cos(t), math.sin(t)
    return np.array([-c * x - s * y, s * x - c * y, -t])


def se2_between(a, b) -> np.ndarray:
    """Pose of b expressed in the frame of a."""
    return se2_compose(se2_inverse(a), b)


def se2_apply(pose, pts: np.ndarray) -> np.ndarray:
    x, y, t = pose
    c, s = math.cos(t), math.sin(t)
    out = np.empty_like(pts)
    out[:, 0] = c * pts[:, 0] - s * pts[:, 1] + x
    out[:, 1] = s * pts[:, 0] + c * pts[:, 1] + y
    return out


# ------------------------------------------------------------------
# Scan preprocessing
# ------------------------------------------------------------------

MIN_RANGE = 2.0          # m, removes the Segway and the person behind it
MAX_RANGE = 40.0         # m
GROUND_CLEARANCE = 0.4   # m above the ground plane
MAX_HEIGHT = 3.0         # m above the ground plane
VOXEL_SIZE = 0.25        # m


def scan_to_2d(points) -> np.ndarray:
    """Convert a velodyne_sync point list/array to a downsampled (N, 2) array."""
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[0] == 0:
        return np.zeros((0, 2))
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]

    r = np.hypot(x, y)
    in_range = (r > MIN_RANGE) & (r < MAX_RANGE)
    if in_range.sum() < 50:
        return np.zeros((0, 2))
    x, y, z = x[in_range], y[in_range], z[in_range]

    # Ground height = most populated 10 cm z bin.
    bins = np.arange(z.min(), z.max() + 0.1, 0.1)
    if len(bins) < 2:
        return np.zeros((0, 2))
    hist, edges = np.histogram(z, bins=bins)
    k = int(np.argmax(hist))
    ground_z = 0.5 * (edges[k] + edges[k + 1])

    dz = np.abs(z - ground_z)
    keep = (dz > GROUND_CLEARANCE) & (dz < MAX_HEIGHT)
    xy = np.column_stack([x[keep], y[keep]])
    if len(xy) == 0:
        return xy

    # 2D voxel grid: average the points that fall in each cell.
    keys = np.floor(xy / VOXEL_SIZE).astype(np.int64)
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    out = np.zeros((len(counts), 2))
    np.add.at(out, inv, xy)
    return out / counts[:, None]


# ------------------------------------------------------------------
# ICP
# ------------------------------------------------------------------

@dataclass
class IcpResult:
    ok: bool
    pose: np.ndarray        # source -> target transform [x, y, yaw]
    rmse: float
    inlier_frac: float
    iterations: int
    reason: str = ""


ICP_MAX_ITER = 40
ICP_DIST_SCHEDULE = ((10, 1.0), (20, 0.5), (ICP_MAX_ITER, 0.3))  # (until_iter, max_corr_dist)
ICP_TOL_TRANS = 1e-4
ICP_TOL_ROT = 1e-5
ICP_MIN_POINTS = 150
ICP_MIN_INLIER_FRAC = 0.5
ICP_MAX_RMSE = 0.15


def _corr_dist(it: int) -> float:
    for until, d in ICP_DIST_SCHEDULE:
        if it < until:
            return d
    return ICP_DIST_SCHEDULE[-1][1]


def icp_2d(source: np.ndarray, target: np.ndarray, target_tree: cKDTree, init) -> IcpResult:
    """Align source points onto target points. Returns the source->target pose."""
    T = np.asarray(init, dtype=float).copy()
    if len(source) < ICP_MIN_POINTS or len(target) < ICP_MIN_POINTS:
        return IcpResult(False, T, float("nan"), 0.0, 0, "too_few_points")

    it = 0
    for it in range(ICP_MAX_ITER):
        src_w = se2_apply(T, source)
        d, idx = target_tree.query(src_w, distance_upper_bound=_corr_dist(it))
        m = np.isfinite(d)
        if m.sum() < ICP_MIN_POINTS:
            return IcpResult(False, T, float("nan"), m.mean(), it, "lost_correspondences")

        p = src_w[m]
        q = target[idx[m]]
        mp, mq = p.mean(axis=0), q.mean(axis=0)
        H = (p - mp).T @ (q - mq)
        U, _, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[1, :] *= -1
            R = Vt.T @ U.T
        t = mq - R @ mp
        inc = np.array([t[0], t[1], math.atan2(R[1, 0], R[0, 0])])
        T = se2_compose(inc, T)

        if np.hypot(inc[0], inc[1]) < ICP_TOL_TRANS and abs(inc[2]) < ICP_TOL_ROT \
                and it >= ICP_DIST_SCHEDULE[-2][0]:
            break

    # Final quality at the tightest correspondence distance.
    src_w = se2_apply(T, source)
    d, _ = target_tree.query(src_w, distance_upper_bound=ICP_DIST_SCHEDULE[-1][1])
    m = np.isfinite(d)
    inlier_frac = float(m.mean())
    rmse = float(np.sqrt(np.mean(d[m] ** 2))) if m.any() else float("nan")

    if inlier_frac < ICP_MIN_INLIER_FRAC:
        return IcpResult(False, T, rmse, inlier_frac, it + 1, "low_overlap")
    if not np.isfinite(rmse) or rmse > ICP_MAX_RMSE:
        return IcpResult(False, T, rmse, inlier_frac, it + 1, "high_rmse")
    return IcpResult(True, T, rmse, inlier_frac, it + 1)