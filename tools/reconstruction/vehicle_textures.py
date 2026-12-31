"""Bake visibility-tested, vehicle-local camera patches from training exposures for FreeView."""
import argparse
import json
import struct
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from gsplat import rasterization
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from torch.nn.functional import normalize

if __package__:
    from .quality import visible
    from .refine_actors import Recording, observations
    from .refine_vehicles import crop
    from .scene import gpu, place
else:
    from quality import visible
    from refine_actors import Recording, observations
    from refine_vehicles import crop
    from scene import gpu, place


PIXEL = np.dtype([('bgr', 'u1', 3), ('confidence', 'u1'), ('depth_mm', '<u2')])
MAX_PIXELS = 32_000_000


def local_camera(view, pose):
    """World-to-camera times the local-to-world transform at this lens's exposure."""
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
    transform[:3, 3] = pose[:3]
    local = (view @ transform)[:3]
    return local, -local[:, :3].T @ local[:, 3]


def select_views(train, limit):
    """Prefer resolved observations, then cover different directions around each vehicle."""
    groups = {}
    for item, other in train:
        _, actor, _, k, view, x, y, _, table, _ = item
        _, eye = local_camera(view, table[actor])
        distance = np.linalg.norm(eye)
        if distance < 1 or distance > 48 or len(x) < 12:
            continue
        support = min(len(x), 300)**.35 * min(k[0, 0]/distance, 90)**.5
        groups.setdefault(actor, []).append((support, eye/distance, np.log(distance), item, other))
    for actor in sorted(groups):
        candidates = groups[actor]
        weights = np.array([v[0] for v in candidates])
        directions = np.stack([v[1] for v in candidates])
        radii = np.array([v[2] for v in candidates])
        separation = np.ones(len(weights))
        for _ in range(min(limit, len(weights))):
            j = np.argmax(weights*separation)
            if weights[j]*separation[j] <= 0:
                break
            yield candidates[j][3:]
            delta = np.linalg.norm(directions-directions[j], axis=1)
            # Include changes in scale for cars approaching along the same ray.
            delta = np.hypot(delta, .35*(radii-radii[j]))
            separation = np.minimum(separation, np.minimum(1., delta/.45))
            separation[delta < .035] = 0


@torch.no_grad()
def visibility(cloud, sample):
    """Integrate only this car's mass and Z moments through the complete scene."""
    k, view, objects = gpu(sample.k), gpu(sample.view), gpu(sample.objects)
    h, w = sample.measured.shape
    index = visible(cloud.data, cloud.ids, objects, view, k, cloud.offset, w, h)
    ids = cloud.ids[index]
    data = cloud.data[index]
    xyz, quat = place(data[:, :3], data[:, 3:7], objects[ids])
    z = xyz @ view[2, :3]+view[2, 3]
    moments = torch.stack((torch.ones_like(z), z, z.square()), 1)*(ids == sample.actor)[:, None]
    result, _, _ = rasterization(xyz, normalize(quat), data[:, 7:10].exp(), data[:, 10].sigmoid(),
                                 moments, view[None], k[None], w, h, near_plane=.4, far_plane=65)
    mass, first, second = result[0].unbind(2)
    mean = first/mass.clamp_min(.001)
    spread = (second/mass.clamp_min(.001)-mean.square()).clamp_min(0).sqrt()
    return torch.stack((mass, mean, spread)).cpu().numpy()


def confidence(mass, depth, spread, context):
    valid = (depth > .5) & (depth < 60)
    # Reject a different measured foreground, including its immediate silhouette.
    blocked = (context > 0) & (context < depth-.12-.01*depth)
    blocked = cv2.dilate(blocked.astype('uint8'), np.ones((5, 5), np.uint8))
    weight = np.clip((mass-.5)/.42, 0, 1) * np.clip(1.25-spread/(.55+.02*depth), 0, 1)
    weight[~valid | (blocked > 0)] = 0
    return cv2.erode(weight, np.ones((3, 3), np.uint8))


def bake(cloud, item, other):
    sample = crop(item, other)
    mass, depth, spread = visibility(cloud, sample)
    weight = confidence(mass, depth, spread, sample.context)
    y, x = np.nonzero(weight > .1)
    if len(x) < 128 or np.ptp(x) < 1 or np.ptp(y) < 1:
        return None
    roi = np.s_[y.min():y.max()+1, x.min():x.max()+1]
    k = sample.k.copy()
    k[:2, 2] -= (x.min(), y.min())
    local, eye = local_camera(sample.view, sample.objects[sample.actor])
    pixels = np.empty(depth[roi].shape, PIXEL)
    pixels['bgr'] = sample.image[roi][:, :, ::-1]
    pixels['depth_mm'] = np.rint(depth[roi].clip(0, 60)*1000)
    pixels['confidence'] = np.rint(weight[roi]*255)
    return k @ local, eye, k[0, 0], pixels


def body_planes(geometry):
    """Fit a robust, vehicle-local convex envelope for texture lookup only."""
    xyz = geometry[geometry[:, 9] > .34, :3]
    if len(xyz) < 768 or not np.isfinite(xyz).all():
        return None
    # Sparse tracks, bikes and large trucks are poor candidates for a single
    # passenger-car envelope. Leave their original V9.6 lookup unchanged.
    span = np.diff(np.quantile(xyz, [.004, .996], axis=0), axis=0)[0]
    if np.any(span < [2.5, 1., .85]) or np.any(span > [6.5, 2.9, 2.7]):
        return None
    heading, tilt = np.meshgrid(np.arange(16)*np.pi/8, np.deg2rad([-45, -18, 0, 20, 36, 55, 72, 84]))
    n = np.stack([np.cos(heading)*np.cos(tilt), np.sin(heading)*np.cos(tilt), np.sin(tilt)], -1)
    n = np.vstack([n.reshape(-1, 3), [0, 0, -1], [0, 0, 1]])
    # Suppress isolated splats far beyond the panel. Use a fixed number of
    # directions regardless of the training density or the render resolution.
    support = np.quantile(xyz @ n.T, .997, axis=0)
    return np.column_stack([n, support]).astype('<f4')


def panel_set(model, patches):
    panels = {}
    for actor in sorted({p[0] for p in patches}):
        first, last = np.searchsorted(model.ids, [actor, actor+1])
        planes = body_planes(model.geom[first:last])
        if planes is not None:
            panels[actor] = planes
    return panels


def write_atlas(path, model, patches, panels=None):
    total = sum(p[-1].size for p in patches)
    if not total or total > MAX_PIXELS or len(patches) > 16384:
        raise ValueError('Empty or oversized atlas, check the scene or reduce --views')
    with path.open('xb') as out:
        out.write(struct.pack('<8s5I', b'RVVT0002' if panels else b'RVVT0001', len(model.times), len(model.layers),
                              len(model.ids), len(patches), total))
        if panels:
            out.write(struct.pack('<2I', len(panels), len(next(iter(panels.values())))))
        model.times.tofile(out)
        offset = 0
        for actor, frame, p, eye, focal, pixels in patches:
            h, w = pixels.shape
            out.write(struct.pack('<5I23f', actor, frame, w, h, offset,
                                  *p.ravel(), *eye, focal, *model.poses[frame, actor]))
            offset += pixels.size
        for patch in patches:
            patch[-1].tofile(out)
        if panels:
            for actor, planes in panels.items():
                out.write(struct.pack('<I', actor))
                planes.tofile(out)


def ego_rows(xyz, route):
    """Conservative cylinder around each recorded roof LiDAR, in the first LiDAR frame."""
    distance, nearest = cKDTree(route[:, :2]).query(xyz[:, :2], distance_upper_bound=.9)
    ids = np.flatnonzero(distance < .9)
    delta = xyz[ids, 2]-route[nearest[ids], 2]
    return ids[(delta > -.9) & (delta < .55)]


def clear_ego(model, route, path):
    if len(route) != len(model.times) or not np.isfinite(route).all():
        raise ValueError('Expected one sensor position per recorded scan')
    static = np.searchsorted(model.ids, 1)
    rows = ego_rows(model.geom[:static, :3], route)
    model.geom[rows, 9] = 0
    # Keep original row numbers for live tracking and articulated layers.
    with path.open('xb') as out:
        out.write(model.header)
        for array in (model.times, model.ids, model.layers, model.poses, model.geom, model.sh):
            array.tofile(out)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scene', 'model', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--holdout', type=int, default=10)
    parser.add_argument('--views', type=int, default=24)
    parser.add_argument('--panels', action='store_true',
                        help='Bake continuous texture coordinates for well-observed cars')
    parser.add_argument('--clear-ego', action='store_true',
                        help='Also export a display RVGS excluding static artifacts along the roof LiDAR path')
    args = parser.parse_args()
    if not 1 <= args.views <= 24 or args.holdout < 2:
        parser.error('Expected 1..24 views and a holdout interval >=2')
    start = time.perf_counter()
    cv2.setNumThreads(1)
    model = Recording(args.model, allow_aligned=True)
    if model.layers is None:
        parser.error('Expected a layered RVGS v2 or v3 scene')
    model.check_holdout(args.holdout)
    train, _ = observations(args.scene, model, args.holdout, layered=True, with_context=True)
    args.out.mkdir(parents=True, exist_ok=False)
    cleared = 0
    if args.clear_ego:
        route = np.loadtxt(args.scene/'poses.csv', ndmin=2)[:, [4, 8, 12]]
        if model.aligned:
            route[:, 2] -= model.poses[:, 0, 2]
        cleared = clear_ego(model, route, args.out/'display.rvgs')
    cloud = model.cloud()
    if args.clear_ego:
        # Recording.cloud clamps opacity during logit conversion.
        cleared_rows = np.flatnonzero(model.geom[:cloud.offset, 9] == 0)
        cloud.data[cleared_rows, 10] = -100
    patches = []
    total = 0
    for item, other in select_views(train, args.views):
        patch = bake(cloud, item, other)
        if patch is None:
            continue
        total += patch[-1].size
        if total > MAX_PIXELS:
            raise ValueError('Atlas exceeds 32M texels, reduce --views')
        patches.append((item[1], item[0], *patch))
    path = args.out/'vehicles.bin'
    panels = panel_set(model, patches) if args.panels else {}
    write_atlas(path, model, patches, panels)
    info = dict(holdout=args.holdout, views_per_vehicle=args.views, train_views=len(train),
                cleared=cleared, patches=len(patches), texels=total, bytes=path.stat().st_size,
                panels=[int(a) for a in panels],
                vehicles=sorted({int(p[0]) for p in patches}), seconds=round(time.perf_counter()-start, 2))
    (args.out/'metrics.json').write_text(json.dumps(info, indent=2)+'\n')
    print(info)


if __name__ == '__main__':
    main()
