"""V9.1. Add measured RGB surface splats to a layered scene and refit static appearance."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

if __package__:
    from .dataset import observations
    from .quality import unpack
    from .refine_actors import Recording
    from .refine_static import step
    from .scene import export_ply
else:
    from dataset import observations
    from quality import unpack
    from refine_actors import Recording
    from refine_static import step
    from scene import export_ply


SURFACE = np.dtype([('xyz', '<f4', 3), ('rgb', 'u1', 3), ('label', 'u1'),
                    ('intensity', '<f4'), ('observations', '<u4'), ('rgb_valid', 'u1')])


def read_surface(path):
    """Read the tagged, real-color output of export_global_map.py, never semantic palette colors."""
    with path.open('rb') as f:
        expected = ['ply', 'format binary_little_endian 1.0']
        if [f.readline(128).decode().strip() for _ in expected] != expected:
            raise ValueError('Expected a binary little-endian PLY')
        row = f.readline(128).split()
        if len(row) != 3 or row[:2] != [b'element', b'vertex']:
            raise ValueError('Missing surface vertex count')
        n = int(row[2])
        fields = ['float x', 'float y', 'float z', 'uchar red', 'uchar green', 'uchar blue',
                  'uchar label', 'float intensity', 'uint observations', 'uchar rgb_valid']
        for field in fields:
            if f.readline(128).decode().strip() != 'property '+field:
                raise ValueError('Expected semantic_rgb_surface.ply from export_global_map.py')
        if (f.readline(128).strip() != b'end_header' or n <= 0 or
                path.stat().st_size != f.tell()+n*SURFACE.itemsize):
            raise ValueError('Surface size mismatch')
        points = np.fromfile(f, SURFACE, count=n)
    if (not np.isfinite(points['xyz']).all() or not points['observations'].all()
            or points['rgb_valid'].max() != 1):
        raise ValueError('Invalid surface geometry, observation count or RGB flags')
    return points


def select_points(points, background, samples, budget):
    valid = points[points['rgb_valid'] == 1]
    xyz = valid['xyz']
    distance = cKDTree(background).query(xyz, workers=4)[0]
    if np.median(distance) > .35:
        raise ValueError('Check map origin and recording alignment')
    # Require static evidence outside moving boxes. Avoid duplicating fitted centers.
    support = cKDTree(samples[:, :3]).query(xyz, distance_upper_bound=.16, workers=4)[0]
    keep = np.flatnonzero((distance >= .035) & np.isfinite(support))
    if not len(keep):
        raise ValueError('No additional supported surface points')
    if len(keep) > budget:
        score = np.minimum(distance[keep], .24) * np.minimum(valid['observations'][keep], 4)**.25
        keep = keep[np.argpartition(score, -budget)[-budget:]]
    return valid[keep], distance[keep]


def augment(model, points, distance):
    """Fit local tangents. Pack covariance into the same format as the existing RVGS."""
    n = np.searchsorted(model.ids, 1)
    tree = cKDTree(points['xyz'])
    geom = np.zeros((len(points), 10), np.float32)
    geom[:, :3] = points['xyz']
    sh = np.zeros((len(points), *model.sh.shape[1:]), np.float32)
    sh[:, 0] = (points['rgb']/255-.5)/.28209479
    for start in range(0, len(points), 32768):
        sl = slice(start, start+32768)
        xyz = geom[sl, :3]
        d, indices = tree.query(xyz, k=12, workers=4)
        patch = geom[indices, :3]
        delta = patch-patch.mean(1, keepdims=True)
        eig, axes = np.linalg.eigh(delta.transpose(0, 2, 1) @ delta/12)
        plane = (eig[:, 0] < .12*eig[:, 1]) & (d[:, -1] < .65)
        radius = np.clip(.41*d[:, 3], .023, .115)
        radius = np.minimum(radius, .55*distance[sl]+.018)
        scales = np.stack((np.where(plane, .18, .52)*radius, .84*radius, radius), 1)
        basis = axes*scales[:, None, :]
        cov = basis @ basis.transpose(0, 2, 1)
        geom[sl, 3:9] = cov[:, [0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]]
        geom[sl, 9] = np.clip(distance[sl]*1.5, .11, .42)
    model.geom = np.concatenate((model.geom[:n], geom, model.geom[n:]))
    model.sh = np.concatenate((model.sh[:n], sh, model.sh[n:]))
    model.ids = np.concatenate((np.zeros(n+len(points), '<u4'), model.ids[n:]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scene', 'model', 'surface', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--holdout', type=int, default=10)
    parser.add_argument('--static-budget', type=int, default=1500000)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    start = time.perf_counter()
    model = Recording(args.model)
    base = int(np.searchsorted(model.ids, 1))
    if args.holdout < 2 or args.epochs < 1 or not base or args.static_budget < base+12:
        parser.error('Check holdout, epochs and additional static budget')
    model.check_holdout(args.holdout)
    frames = json.loads((args.scene/'cameras.json').read_text())['frames']
    if [f['lidar_timestamp']*1000 for f in frames] != model.times.tolist():
        raise ValueError('Scene and model timestamps must match')
    points = read_surface(args.surface)
    args.out.mkdir(parents=True, exist_ok=False)
    samples, train, test = observations(args.scene, 2, len(frames), args.holdout,
                                       exclude_repeats=True, align_masks=True)
    report = dict(train_views=len(train), evaluation_views=len(test), holdout=args.holdout,
                  surface_includes_evaluation_frames=True, epochs=args.epochs,
                  original_static=base, surface_points=len(points), static_budget=args.static_budget)
    del test
    print(report, flush=True)
    seeds, distance = select_points(points, model.geom[:base, :3], samples, args.static_budget-base)
    del points, samples
    if len(seeds) < 12:
        raise ValueError('Need at least 12 new surface samples')
    augment(model, seeds, distance)
    cloud = model.cloud()
    report.update(added=len(seeds), static=cloud.offset, dynamic=len(model.ids)-cloud.offset)
    print(report, flush=True)
    del seeds, distance
    # The thinnest axis in the covariance defines the direction of strongest anchoring.
    planes = torch.zeros((cloud.offset, 4), device=cloud.data.device)
    planes[:, :3] = cloud.prior[:cloud.offset, 3:]
    rng = np.random.default_rng(42)
    for epoch in range(args.epochs):
        for j, i in enumerate(rng.permutation(len(train))):
            progress = (epoch+j/len(train))/args.epochs
            step(cloud, planes, train[i], .75*(1-.88*progress), adaptive=True)
            if j % 250 == 0:
                print('epoch', epoch+1, 'step', j, 'elapsed', round(time.perf_counter()-start, 2), flush=True)
    del train
    report['updated'] = model.save(args.out/'surface.rvgs', cloud, static=True)
    export_ply(unpack(cloud.data[:cloud.offset]), args.out/'scene.ply')
    report.update(seconds=round(time.perf_counter()-start, 2),
                  peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20))
    (args.out/'metrics.json').write_text(json.dumps(report, indent=2)+'\n')
    print(report)


if __name__ == '__main__':
    main()
