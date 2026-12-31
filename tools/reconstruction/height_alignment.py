"""Estimate a vertical datum for a static map from overlapping road returns."""
import numpy as np
from scipy.linalg import solveh_banded

# Limit both time and distance. In particular do not link a bridge to the road below it.
WINDOW = 24


def road_cells(xyz, pose, sensor_height):
    """One return per quarter-metre world XY cell, for relative height voting only."""
    world = xyz @ pose[:, :3].T + pose[:, 3]
    delta = world-pose[:, 3]
    radius2 = np.square(delta[:, :2]).sum(1)
    ground = (radius2 > 2.4**2) & (radius2 < 21**2)
    ground &= (delta[:, 2] > -sensor_height-1.) & (delta[:, 2] < -sensor_height+.65)
    points = world[ground]
    cells = np.floor(points[:, :2]*4).astype(np.int32)
    keys, rows = np.unique(cells.view(np.int64).ravel(), return_index=True)
    return keys, points[rows, 2]


def constraints(scans, route):
    """A median per pair suppresses outliers from curbs, vehicles and foreground edges."""
    for i, (keys, z) in scans.items():
        for j in range(i+1, min(len(route), i+WINDOW)):
            if j not in scans or np.linalg.norm(route[i]-route[j]) > 15.:
                continue
            _, a, b = np.intersect1d(keys, scans[j][0], assume_unique=True, return_indices=True)
            if len(a) < 40:
                continue
            delta = z[a]-scans[j][1][b]
            offset = np.median(delta)
            error = np.abs(delta-offset)
            support = np.mean(error < .05)
            if support >= .5:
                weight = np.sqrt(min(len(a)/200, 1.))*support/(.01+np.median(error))
                yield i, j, offset, weight


def solve_offsets(rows, count):
    """Robust banded graph solve, fixing the first scan and interpolating unobserved frames."""
    if not len(rows) or count < 2:
        raise ValueError('Insufficient overlapping road scans for vertical registration')
    rows = np.asarray(rows, dtype=np.float64)
    if (rows.ndim != 2 or rows.shape[1] != 4 or not np.isfinite(rows).all()
            or not np.equal(rows[:, :2], np.floor(rows[:, :2])).all()):
        raise ValueError('Invalid road height constraint')
    first, last, delta, strength = rows.T
    i, j = first.astype(int), last.astype(int)
    lag = j-i
    if (np.any(i < 0) or np.any(j >= count) or np.any(lag <= 0) or np.any(lag >= WINDOW)
            or np.any(strength <= 0)):
        raise ValueError('Invalid road height constraint')
    height = np.zeros(count)
    for step in range(4):
        weights = strength**2
        if step:
            weights /= 1+np.square((height[j]-height[i]-delta)/.025)
        # A first-difference prior fills held frames without introducing a step
        # in the rendered road. The matrix bandwidth is independent of route length.
        matrix = np.zeros((min(count, WINDOW), count))
        matrix[0] = 72.
        matrix[0, [0, -1]] = 36.
        matrix[1, :-1] = -36.
        np.add.at(matrix[0], i, weights)
        np.add.at(matrix[0], j, weights)
        np.add.at(matrix, (lag, i), -weights)
        rhs = np.zeros(count)
        np.add.at(rhs, i, -weights*delta)
        np.add.at(rhs, j, weights*delta)
        # Eliminating the anchor leaves at most count-1 bands, in particular
        # a scalar positive diagonal for a two-scan recording.
        height[1:] = solveh_banded(matrix[:count-1, 1:], rhs[1:], lower=True)
    return height


def align(scene, poses, frames, stride):
    """Only training scans participate in solving or weighting the height corrections."""
    if (len(poses) != len(frames) or not np.isfinite(poses).all()
            or not 2 <= stride <= len(frames)):
        raise ValueError('Invalid trajectory or holdout interval')
    scans = {}
    for i, frame in enumerate(frames):
        if (i+1) % stride:
            xyz = np.fromfile(scene/f'pointcloud/{i:06d}.bin', '<f4').reshape(-1, 4)[:, :3]
            scans[i] = road_cells(xyz, poses[i], frame['lidar_translation'][2])
    rows = list(constraints(scans, poses[:, :, 3]))
    offsets = solve_offsets(rows, len(poses))
    i, j, z, _ = np.array(rows).T
    residual = z+offsets[i.astype(int)]-offsets[j.astype(int)]
    return offsets, dict(scans=len(scans), pairs=len(rows), max_offset_m=float(abs(offsets).max()),
                         median_before_m=float(np.median(abs(z))), median_after_m=float(np.median(abs(residual))))
