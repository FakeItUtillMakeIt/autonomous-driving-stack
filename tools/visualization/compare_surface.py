"""Paired six-camera optical depth diagnostics on a subsequent LiDAR scan.

Example: python compare_surface.py SCENE BASE_DUMP NEW_DUMP report.json --stride 4
Each dump has %06d.bin files containing little-endian float32 camera_z in
[6,225,400] order, before display composition. This checks camera surfaces,
not the quality of unobserved surfaces or the final framebuffer.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

SHAPE = (6, 225, 400)
KERNEL = np.ones((5, 5), np.uint8)


def scan(path):
    points = np.fromfile(path, '<f4').reshape(-1, 4)[:, :3].astype(np.float64)
    return points[np.isfinite(points).all(axis=1)]


def register(points, source, target):
    """Move a scan from source to target LiDAR coordinates, using world poses."""
    world = points @ source[:, :3].T + source[:, 3]
    return (world - target[:, 3]) @ target[:, :3]


def zbuffer(points, projection, *, keep_ids=False):
    # The surface builder bins each 4x4 source patch at floor(uv / 4).
    p = np.asarray(projection, np.float64).reshape(3, 4)
    q = points @ p[:, :3].T + p[:, 3]
    x, y, z = q.T
    h, w = SHAPE[1:]
    inside = (z > 0) & (x >= 0) & (y >= 0) & (x < 4*w*z) & (y < 4*h*z)
    u, v = (q[inside, :2] / (4*z[inside, None])).astype(np.int32).T
    buf = np.full((h, w), np.inf, np.float32)
    depths = z[inside].astype(np.float32)
    np.minimum.at(buf, (v, u), depths)
    if not keep_ids:
        return buf
    # Preserve point identity across projections, including equal-depth ties.
    # Closer returns outside the scoring range still occlude valid targets.
    nearest = (depths == buf[v, u]) & (depths >= 3) & (depths <= 35)
    return buf, np.flatnonzero(inside)[nearest], v[nearest], u[nearest]


def shared_views(points, projections):
    """Future scan depths and camera-cell masks with a shared visible return."""
    views = [zbuffer(points, projection, keep_ids=True) for projection in projections]
    visibility = np.zeros(len(points), np.int32)
    for _, ids, _, _ in views:
        # One projected cell at most per 3-D point per camera.
        visibility[ids] += 1
    for buf, ids, v, u in views:
        overlap = np.zeros(buf.shape, bool)
        shared = visibility[ids] >= 2
        overlap[v[shared], u[shared]] = True
        yield buf, overlap


def groups(future, current):
    # Only sensor returns determine group membership. Very distant Z is
    # deliberately compressed by the render pipeline beyond 35 metres.
    valid = np.isfinite(future)
    target = valid & (future >= 3) & (future <= 35)
    count = cv2.filter2D(valid.astype(np.float32), -1, KERNEL, borderType=cv2.BORDER_CONSTANT)
    lo = cv2.erode(np.where(valid, future, 1e6), KERNEL)
    hi = cv2.dilate(np.where(valid, future, 0.), KERNEL)
    enough = target & (count >= 3)
    edge = enough & (hi-lo > .75+.06*future)
    smooth = enough & (hi-lo < .15+.02*future)
    unseen = ~np.isfinite(current)
    return {'all': target, 'edge': edge, 'smooth': smooth,
            'no_current_hit': target & unseen,
            'edge_no_current_hit': edge & unseen, 'smooth_no_current_hit': smooth & unseen}


def summarize(chunks):
    rows = np.concatenate(chunks)
    n = len(rows)
    valid = np.isfinite(rows[:, 1:]) & (rows[:, 1:] > 0)
    common = valid.all(axis=1)
    n_common = int(common.sum())
    result = dict(targets=n, common=n_common, baseline_only=int(valid[:, 0].sum())-n_common,
                  candidate_only=int(valid[:, 1].sum())-n_common)
    for k, name in enumerate(('baseline', 'candidate')):
        z = rows[:, k+1]
        good = valid[:, k]
        error = np.abs(z.astype(np.float64) - rows[:, 0])
        both = error[common]
        result[name] = dict(
            coverage_pct=100*float(good.mean()) if n else None,
            capped_mae_including_missing_m=float(np.where(good, np.minimum(error, 1.), 1.).mean()) if n else None,
            common_mae_m=float(both.mean()) if n_common else None,
            common_median_m=float(np.median(both)) if n_common else None,
            common_p90_m=float(np.percentile(both, 90)) if n_common else None,
            common_bad_pct=100*float((both > .25+.02*rows[common, 0]).mean()) if n_common else None)
    a, b = result['baseline'], result['candidate']
    result['change_pct'] = {key: 100*(b[key]/a[key]-1) if a[key] else None
                            for key in ('common_mae_m', 'capped_mae_including_missing_m')}
    return result


def read_grid(path):
    if path.stat().st_size != np.prod(SHAPE)*4:
        raise ValueError(f"Expected float32 {SHAPE} in {path}")
    return np.fromfile(path, '<f4').reshape(SHAPE)


def evaluate(scene, baseline, candidate, stride):
    manifest = json.loads((scene/'cameras.json').read_text())
    frames = manifest['frames']
    raw = np.loadtxt(scene/'poses.csv', ndmin=2)
    if (stride < 1 or len(frames) < 2 or raw.shape != (len(frames), 13)
            or not np.isfinite(raw).all() or not np.array_equal(raw[:, 0], np.arange(len(frames)))):
        raise ValueError('Need consecutive pose IDs, at least two frames and positive stride')
    poses = raw[:, 1:].reshape(-1, 3, 4)
    pairs, skipped = [], []
    values = {}
    for i in range(0, len(frames)-1, stride):
        frame, nxt = frames[i:i+2]
        cams = frame['cameras']
        if (frame['frame_id'] != i or nxt['frame_id'] != i+1 or len(cams) != SHAPE[0]
                or [cam['name'] for cam in cams] != manifest['camera_order']
                or nxt['lidar_timestamp'] <= frame['lidar_timestamp']):
            raise ValueError(f'Invalid IDs, camera order or lidar time at frame {i}')
        # A long exposure offset can straddle the next scan. Exclude the whole
        # six-camera pair from both methods, retaining a fixed target offset.
        latest = max(c['timestamp'] for c in cams)
        if nxt['lidar_timestamp'] <= latest:
            skipped.append(dict(frame_id=i, latest_camera_timestamp=latest,
                                target_lidar_timestamp=nxt['lidar_timestamp']))
            continue
        pairs.append(i)
        fname = f'{i:06d}.bin'
        a, b = read_grid(baseline/fname), read_grid(candidate/fname)
        cloud = scan(scene/'pointcloud'/fname)
        future = register(scan(scene/'pointcloud'/f'{i+1:06d}.bin'), poses[i+1], poses[i])
        projections = [cam['projection'] for cam in cams]
        for k, (z, overlap) in enumerate(shared_views(future, projections)):
            current = zbuffer(cloud, projections[k])
            masks = groups(z, current)
            masks['overlap'] = masks['all'] & overlap
            masks['overlap_edge'] = masks['edge'] & overlap
            masks['overlap_no_current_hit'] = masks['no_current_hit'] & overlap
            for group, mask in masks.items():
                values.setdefault(group, []).append(np.column_stack((z[mask], a[k][mask], b[k][mask])))
    if not pairs:
        raise ValueError('No target scans later than all source cameras')
    return {
        'skipped_nonfuture': skipped,
        'scene': scene.name, 'source_frames': pairs, 'stride': stride, 'target_offset': 1,
        'camera_order': manifest['camera_order'], 'camera_frames': len(pairs)*SHAPE[0],
        'groups': {key: summarize(rows) for key, rows in values.items()},
        'definitions': {
            'targets': 'Nearest future scan optical Z per 4x4 image cell in [3,35] m, pose-compensated into current cameras. Pool camera-cell hits; overlapping views can count the same point.',
            'overlap': 'The same future LiDAR point is nearest in a 4x4 cell of at least two calibrated cameras, with optical Z in [3,35] m in both. Tied depths are allowed. Cells are counted per camera, once each. Overlap edge and no_current_hit use the source camera masks.',
            'no_current_hit': 'No return from this frame in the same 4x4 cell. Neighbouring cells and earlier scans may still contain observations.',
            'edge_smooth': 'At least 3 future occupied cells in a centred 5x5 window. Z span > 0.75+0.06Z m for edge, < 0.15+0.02Z m for smooth. Other hits remain in all.',
            'common': 'Both predictions positive and finite. MAE, P90, median and bad rate (>0.25+0.02Z m) use identical common cells. Coverage is per prediction over all targets.',
            'capped_mae_including_missing_m': 'Mean min(abs(error),1 m) over fixed targets. Missing predictions cost 1 m. Negative change_pct denotes lower error.',
            'limitations': 'Subsequent LiDAR is a sparse proxy, not camera truth. Moving objects, disocclusion, pose error, scan timing and subpixel sampling affect results. No evaluation of post-render hole filling or texture quality.'
        }
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('scene', 'baseline', 'candidate', 'result'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--stride', type=int, default=4)
    args = parser.parse_args()
    if args.result.suffix.lower() != '.json' or args.result.resolve() == (args.scene/'cameras.json').resolve():
        parser.error('Use a separate JSON report path')
    cv2.setNumThreads(1)
    scores = evaluate(args.scene, args.baseline, args.candidate, args.stride)
    args.result.write_text(json.dumps(scores, indent=2, allow_nan=False)+'\n')
    if scores['skipped_nonfuture']:
        print('Excluded nonfuture scan pairs:', scores['skipped_nonfuture'])
    for key, group in scores['groups'].items():
        print(key, 'targets', group['targets'], 'common', group['common'],
              'change %', group['change_pct'])
