"""Check capture geometry and score paired surface dumps against unseen next images.

python validate_views.py SCENE report.json [--baseline DIR --candidate DIR] [--vertex-bgr]
Inputs must be causal dumps produced before consuming the target scan/images.
The target LiDAR and RGB are only read by the evaluator. The check does not
certify extrinsics or assess ego-car overlays, post-fill or final video.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .compare_surface import SHAPE, read_grid, scan, zbuffer
else:
    from compare_surface import SHAPE, read_grid, scan, zbuffer


N, H, W = SHAPE
Y, X = np.mgrid[:H, :W].astype(np.float32)
RAYS = np.stack((X*4+1.5, Y*4+1.5, np.ones_like(X)), -1)
WINDOW = np.ones((5, 5), np.uint8)


def statistics(a):
    a = np.asarray(a)
    if not a.size:
        return None
    return dict(median=float(np.median(a)), p95=float(np.percentile(a, 95)), max=float(a.max()))


def matrix(values):
    p = np.asarray(values, np.float64).reshape(3, 4)
    if not np.isfinite(p).all() or np.linalg.cond(p[:, :3]) > 1e7:
        raise ValueError("Non-finite or singular calibration")
    return p


def roundtrip(frame, camera):
    """Consistency of redundant calibration fields, not a physical accuracy claim."""
    p = matrix(camera['projection'])
    if abs(np.linalg.norm(p[2, :3])-1) > 1e-3:
        raise ValueError("Projection must yield metric optical depth")
    if 'pixel_depth_to_lidar_ego' not in camera:
        return None
    rays = matrix(camera['pixel_depth_to_lidar_ego']).copy()
    rays[:, 3] -= frame['lidar_translation']
    x, y, z = np.meshgrid([0, 2*W, 4*W-1], [0, 2*H, 4*H-1], [3., 12., 35.])
    uvz = np.stack((x*z, y*z, z), axis=-1)
    xyz = uvz @ rays[:, :3].T + rays[:, 3]
    q = xyz @ p[:, :3].T + p[:, 3]
    if not np.isfinite(q).all() or np.any(q[..., 2] <= 0):
        raise ValueError("Invalid inverse projection")
    return float(np.linalg.norm(q[..., :2]/q[..., 2:] - uvz[..., :2]/z[..., None], axis=-1).max())


def capture(scene):
    manifest = json.loads((scene/'cameras.json').read_text())
    frames = manifest['frames']
    order = manifest['camera_order']
    rows = np.loadtxt(scene/'poses.csv', ndmin=2)
    count = len(frames)
    if (count < 2 or manifest.get('num_frames', count) != count or len(set(order)) != N or
            len(order) != N or rows.shape != (count, 13) or not np.isfinite(rows).all() or
            not np.array_equal(rows[:, 0], np.arange(count))):
        raise ValueError("Expected consecutive poses and six unique camera names")
    poses = rows[:, 1:].reshape(-1, 3, 4)
    rot = poses[:, :, :3]
    if (np.max(np.abs(rot @ rot.transpose(0, 2, 1)-np.eye(3))) > 1e-3 or
            np.min(np.linalg.det(rot)) < .999):
        raise ValueError("Invalid pose rotation")
    times = np.empty((count, N+1), np.int64)
    residual = [[] for _ in order]
    repeated = set()
    seen = set()
    for i, frame in enumerate(frames):
        cams = frame['cameras']
        if frame['frame_id'] != i or [c['name'] for c in cams] != order:
            raise ValueError(f'Incorrect frame ID or camera order at {i}')
        times[i] = [frame['lidar_timestamp']] + [c['timestamp'] for c in cams]
        for k, camera in enumerate(cams):
            err = roundtrip(frame, camera)
            if err is not None:
                residual[k].append(err)
            path = scene/camera['image']
            stat = path.stat()
            key = (stat.st_dev, stat.st_ino)
            if key in seen:
                repeated.add(i)
            seen.add(key)
    dt = np.diff(times, axis=0)
    if np.any(dt[:, 0] <= 0) or np.any(dt[:, 1:] < 0):
        raise ValueError("Non-increasing scan times or camera time reversal")
    qc = {}
    for k, name in enumerate(order):
        offset = (times[:, k+1]-times[:, 0])/1000.
        qc[name] = dict(median_offset_ms=float(np.median(offset)), abs_offset_ms=statistics(abs(offset)),
                        above_60ms=int((abs(offset) > 60).sum()), repeated_times=int((dt[:, k+1] == 0).sum()),
                        inverse_checked=len(residual[k]), roundtrip_px=statistics(residual[k]))
    speed = np.linalg.norm(np.diff(poses[:, :, 3], axis=0), axis=1)*1e6/dt[:, 0]
    info = dict(cameras=qc, frames=count, lidar_interval_ms=statistics(dt[:, 0]/1000.),
                ego_speed_m_s=statistics(speed), reused_image_frames=sorted(repeated))
    return frames, poses, times, repeated, info


def pairs(times, repeated, stride):
    if stride < 1:
        raise ValueError("Stride must be positive")
    selected, excluded = [], []
    for i in range(0, len(times)-1, stride):
        latest = times[i].max()
        if times[i+1].min() <= latest or i+1 in repeated:
            excluded.append(dict(source=i, next_lidar_nonfuture=bool(times[i+1, 0] <= latest),
                                 next_rgb_nonfuture=bool(times[i+1, 1:].min() <= latest),
                                 next_image_reused=i+1 in repeated))
        else:
            selected.append(i)
    return selected, excluded


def image(scene, camera):
    img = cv2.imread(str(scene/camera['image']), cv2.IMREAD_REDUCED_COLOR_4)
    if img is None or img.shape != (H, W, 3):
        raise ValueError(f"Expected 1600x900 source image {camera['image']}")
    return img


def edge_residual(img, z):
    """Distance from projected near-side scan jumps to RGB edges vs shifted control."""
    far = cv2.dilate(np.where(np.isfinite(z), z, 0.), WINDOW)
    edge = (z >= 3) & (z <= 35) & (far > z+.75+.06*z)
    y, x = np.nonzero(edge[:, 6:-6])
    x += 6
    canny = cv2.Canny(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 60, 130)
    if not canny.any():
        return np.empty((0, 3))
    dist = cv2.distanceTransform(255-canny, cv2.DIST_L2, 3)
    return np.stack((dist[y, x], dist[y, x-6], dist[y, x+6]), axis=1)*4


def reproject(src, dst, pose, nxt, depth, color):
    """Forward project each valid source centre once. Nearest optical Z wins."""
    pin, pout = matrix(src['projection']), matrix(dst['projection'])
    # Compose the projection once per view. No target observations participate.
    rel = nxt[:, :3].T @ pose[:, :3]
    offset = nxt[:, :3].T @ (pose[:, 3]-nxt[:, 3])
    a = pout[:, :3] @ rel @ np.linalg.inv(pin[:, :3])
    b = pout[:, :3] @ offset + pout[:, 3] - a @ pin[:, 3]
    valid = (depth > 1) & (depth <= 35) & np.isfinite(depth)
    q = (RAYS[valid] @ a.T.astype(np.float32))*depth[valid, None]+b.astype(np.float32)
    x, y, z = q.T
    # Test bounds after division: fp32 homogeneous coordinates can round a
    # projected pixel onto the far border even if x < 4*W*z was true.
    front = z > .1
    x[front] /= 4*z[front]
    y[front] /= 4*z[front]
    inside = front & (x >= 0) & (x < W) & (y >= 0) & (y < H)
    u, v = q[inside, :2].astype(np.int32).T
    buf = np.full((H, W), np.inf, np.float32)
    np.minimum.at(buf, (v, u), z[inside])
    wins = z[inside] == buf[v, u]
    out = np.zeros_like(color)
    out[v[wins], u[wins]] = color[valid][inside][wins]
    return buf, out


def score(target, rgb, predictions):
    # Fixed target population; either method can miss it or project the wrong layer.
    target_z = target[:, None]
    pred_z = np.column_stack([item[0] for item in predictions])
    finite = np.isfinite(pred_z) & (pred_z > 0)
    tolerance = .35+.04*target_z
    close = finite & (np.abs(pred_z-target_z) <= tolerance)
    valid = close.all(axis=1)
    stats = dict(targets=len(target), common_depth_consistent=int(valid.sum()))
    if not len(target):
        return stats
    for k, name in enumerate(('baseline', 'candidate')):
        error = np.abs(predictions[k][1].astype(np.float32)-rgb)
        delta = pred_z[:, k]-target
        mse = float(np.mean(np.square(error[valid]), dtype=np.float64)) if valid.any() else None
        stats[name] = dict(
            coverage_pct=100*float(finite[:, k].mean()),
            consistent_pct=100*float(close[:, k].mean()),
            in_front_pct=100*float((finite[:, k] & (delta < -tolerance[:, 0])).mean()),
            behind_pct=100*float((finite[:, k] & (delta > tolerance[:, 0])).mean()),
            shared_mae_rgb255=float(error[valid].mean(dtype=np.float64)) if valid.any() else None,
            shared_psnr_db=float(10*np.log10(255**2/mse)) if mse else None,
            penalized_mae64=float(np.where(close[:, k], error.mean(axis=1).clip(max=64), 64).mean(dtype=np.float64)))
    return stats


def validate(scene, stride=4, baseline=None, candidate=None, vertex_bgr=False):
    if ((baseline is None) != (candidate is None)) or (vertex_bgr and baseline is None):
        raise ValueError("Supply both surface dump folders, or neither for QC")
    frames, poses, times, repeated, qc = capture(scene)
    selected, excluded = pairs(times, repeated, stride)
    if not selected:
        raise ValueError("No strictly future six-view targets")
    report = dict(scene=scene.name, qc=qc, stride=stride, source_frames=selected,
                  excluded=excluded, target_views=len(selected)*N)
    residual = [[] for _ in range(N)]
    luminance = np.zeros((N, 256), np.int64)
    rows = []
    for i in selected:
        cloud = scan(scene/'pointcloud'/f'{i:06d}.bin')
        if baseline is not None:
            future = scan(scene/'pointcloud'/f'{i+1:06d}.bin')
            dirs = (baseline, candidate)
            grids = [read_grid(path/f'{i:06d}.bin') for path in dirs]
            if vertex_bgr:
                colors = [np.fromfile(path/f'{i:06d}.bgr', np.uint8).reshape(*SHAPE, 3) for path in dirs]
        for k, src in enumerate(frames[i]['cameras']):
            source = image(scene, src)
            gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
            luminance[k] += np.bincount(gray.ravel(), minlength=256)
            current_z = zbuffer(cloud, src['projection'])
            residual[k].append(edge_residual(source, current_z))
            if baseline is None:
                continue
            dst = frames[i+1]['cameras'][k]
            preds = [reproject(src, dst, poses[i], poses[i+1], depth[k], colors[j][k] if vertex_bgr else source)
                     for j, depth in enumerate(grids)]
            truth = zbuffer(future, dst['projection'])
            mask = (truth >= 3) & (truth <= 35)
            target = image(scene, dst)
            far = cv2.dilate(np.where(np.isfinite(truth), truth, 0.), WINDOW)
            near = cv2.erode(np.where(np.isfinite(truth), truth, 1e6), WINDOW)
            edge = (far-near)[mask] > .75+.06*truth[mask]
            rows.append(np.column_stack((truth[mask], target[mask], preds[0][0][mask], preds[0][1][mask],
                                         preds[1][0][mask], preds[1][1][mask], edge)))
    for name, values, hist in zip(qc['cameras'], residual, luminance):
        err = np.concatenate(values)
        qc['cameras'][name].update(
            source_gray_median=int(np.searchsorted(hist.cumsum(), hist.sum()/2)),
            source_gray_below16_pct=100*float(hist[:16].sum()/hist.sum()),
            edge_samples=len(err), lidar_to_edge_px=statistics(err[:, 0]),
            shifted_control_px=statistics(err[:, 1:]))
    if rows:
        report['source_color'] = 'vertex_bgr' if vertex_bgr else 'raw_image'
        data = np.concatenate(rows)
        for group, arr in (('all', data), ('edge', data[data[:, -1] > 0])):
            report[group] = score(arr[:, 0], arr[:, 1:4], [(arr[:, j], arr[:, j+1:j+4]) for j in (4, 8)])
    report['notes'] = [
        'Offsets use camera minus scan timestamps in ms. Roundtrip checks internal consistency of projection and inverse rays at 27 probes per frame, not physical calibration accuracy.',
        'Source gray statistics pool all quarter-scale pixels sampled for each camera, 0..255. Very low exposure reduces reliable RGB edges and may depress absolute RGB error. No luminance-based exclusions.',
        'Near-side 5x5 depth jumps >0.75+0.06Z m at sampled sources are compared to nearest quarter-scale Canny edge vs +/-24 px horizontal shifts. Reported in equivalent original pixels. Texture and occlusion can confound this indicator.',
        'Target i+1 is excluded unless its LiDAR and all images follow every source sensor and images were not already used. Evaluate causal source dumps only. This split is temporal, not proof of scene-level training isolation.',
        'Forward splat 4x4 cell centres to the same camera, nearest Z per target cell. Fixed targets are nearest future scan optical depths 3..35 m. Edge uses 5x5 scan span >0.75+0.06Z m.',
        'Coverage reports any prediction. Depth agreement uses |dZ| <=0.35+0.04Z m. Foreground/background conflicts are not confirmed occlusions. RGB MAE and PSNR use the common agreeing cells only. PSNR is null at zero MSE or no common cells.',
        'Penalized MAE averages per-cell RGB absolute errors capped at 64, assigning 64 for missing or depth-inconsistent cells over fixed targets. Lower is better.',
        'Static pose warp ignores moving objects, disocclusion, camera gain and timing error. No hole filling or final display compositing. Aggregates count overlapping camera cells separately.'
    ]
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', type=Path)
    parser.add_argument('result', type=Path)
    parser.add_argument('--stride', type=int, default=4)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--candidate', type=Path)
    parser.add_argument('--vertex-bgr', action='store_true')
    args = parser.parse_args()
    if args.result.suffix.lower() != '.json' or args.result.resolve() == (args.scene/'cameras.json').resolve():
        parser.error('Use a separate JSON report path')
    cv2.setNumThreads(1)
    result = validate(args.scene, args.stride, args.baseline, args.candidate, args.vertex_bgr)
    args.result.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print('Target views', result['target_views'], 'excluded', [p['source'] for p in result['excluded']])
    if 'all' in result:
        print(result['all'])
