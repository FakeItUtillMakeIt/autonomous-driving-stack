"""Offline RGB gain calibration from overlapping static LiDAR observations."""
from itertools import groupby

import cv2
import numpy as np
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import spsolve


def camera_order(frames):
    if not frames:
        raise ValueError('Empty camera sequence')
    names = [c['name'] for c in frames[0]['cameras']]
    if len(names) != 6 or len(set(names)) != 6 or any(
            [c['name'] for c in f['cameras']] != names for f in frames):
        raise ValueError('Expected six cameras in a consistent order')
    return names


def patches(item):
    # Reject silhouettes, very dark patches and clipped channels before computing log ratios.
    z = item.depth
    valid = (z > 3) & (z < 45) & (item.layer == 0)
    valid &= cv2.dilate(item.layer, np.ones((13, 13), 'uint8')) == 0
    low = cv2.erode(np.where(z > 0, z, 100.), np.ones((5, 5), 'uint8'))
    valid &= z-low < .15+.025*z
    if item.camera == 'CAM_BACK':
        valid[int(.89*len(z)):] = False
    y, x = np.nonzero(valid)
    rgb = cv2.blur(item.rgb, (5, 5))[y, x].astype('f')
    ok = (rgb.min(1) > 22) & (rgb.max(1) < 232)
    y, x = y[ok], x[ok]
    cam = (np.column_stack((x+.5, y+.5, np.ones(len(x)))) @ np.linalg.inv(item.k).T)*z[y, x, None]
    world = (cam-item.view[:3, 3]) @ item.view[:3, :3]
    # Only use a destination with nearby, depth-consistent support.
    lookup = np.zeros(z.shape, np.int32)
    lookup[y, x] = np.arange(1, len(x)+1)
    return world, np.log(rgb[ok]), lookup, z[y, x]


def match(source, dest, camera):
    world, rgb, _, _ = source
    _, other, lookup, depth = dest
    h, w = lookup.shape
    projection = camera.k @ camera.view[:3]
    x, y, z = (world @ projection[:, :3].T+projection[:, 3]).T
    index = np.flatnonzero((z > 3) & (x >= 0) & (x < w*z) & (y >= 0) & (y < h*z))
    u, v = (x[index]/z[index]).astype(int), (y[index]/z[index]).astype(int)
    rows = lookup[v, u]-1
    # Prefer the exact pixel. Search a small neighborhood for sparse scan lines.
    missing = np.flatnonzero(rows < 0)
    if len(missing):
        dy, dx = np.mgrid[-2:3, -2:3].reshape(2, -1)
        order = (dx*dx+dy*dy).argsort()
        near = lookup[(v[missing, None]+dy[order]).clip(0, h-1),
                      (u[missing, None]+dx[order]).clip(0, w-1)]
        rows[missing] = near[np.arange(len(near)), (near > 0).argmax(1)]-1
    found = rows >= 0
    index, rows = index[found], rows[found]
    ok = abs(z[index]-depth[rows]) < .12+.018*z[index]
    ratios = other[rows[ok]]-rgb[index[ok]]
    if len(ratios) < 12:
        return None
    shift = np.median(ratios, axis=0)
    inliers = np.max(np.abs(ratios-shift), axis=1) < .14
    if inliers.sum() < max(10, len(ratios)*.35):
        return None
    return np.median(ratios[inliers], axis=0), int(inliers.sum())


def constraints(items, names):
    """Same-time neighbors and same-lens revisits, indexed on the full scan timeline."""
    previous = {}
    for i, group in groupby(items, key=lambda t: t.frame):
        cameras = list(group)
        samples = [patches(c) for c in cameras]
        for j, item in enumerate(cameras):
            slot = 6*i+names.index(item.camera)
            for k in range(j):
                paired = match(samples[k], samples[j], item)
                if paired is not None:
                    yield 6*i+names.index(cameras[k].camera), slot, *paired
            if item.camera in previous:
                stamp, row, source = previous[item.camera]
                if 0 < item.stamp-stamp <= 300000:
                    paired = match(source, samples[j], item)
                    if paired is not None:
                        yield row, slot, *paired
            previous[item.camera] = item.stamp, slot, samples[j]


def solve(times, pairs):
    """Robust log-space differences with an identity prior and time-aware smoothing."""
    n = 6*len(times)
    dt = np.diff(np.asarray(times, dtype=np.int64))/1.e9
    if not len(dt) or (dt <= 0).any():
        raise ValueError('Invalid scan timestamps')
    links = [(i, i+6, np.zeros(3), 3.*min(.1/gap, 1.))
             for frame, gap in enumerate(dt) if gap <= .3 for i in range(6*frame, 6*frame+6)]
    for a, b, ratio, count in pairs:
        links.append((a, b, ratio, min(1., count/100.)*(2 if a//6 == b//6 else 5)))
    if not links:
        return np.ones((len(times), 6, 3), dtype='<f4')
    a, b, rhs, weights = zip(*links)
    row = np.arange(len(links))
    mat = coo_matrix((np.repeat([1., -1.], len(row)), (np.r_[row, row], np.r_[a, b])),
                     shape=(len(row), n)).tocsr()
    rhs = np.asarray(rhs)
    estimate = np.zeros((n, 3))
    for _ in range(4):
        residual = np.abs(mat @ estimate-rhs).mean(1)
        robust = np.asarray(weights)/np.hypot(1., residual/.06)
        normal = mat.T.multiply(robust).tocsr()
        estimate = spsolve(normal @ mat + .12*eye(n), normal @ rhs)
    return np.exp(np.clip(estimate, -.14, .14)).reshape(-1, 6, 3).astype('<f4')


def agreement(pairs, gains):
    log = np.log(gains.reshape(-1, 3))
    errors = [np.abs(ratio-log[a]+log[b]).mean() for a, b, ratio, _ in pairs if a//6 == b//6]
    return dict(pairs=len(errors), mean_abs_log_rgb=float(np.mean(errors)) if errors else None)
