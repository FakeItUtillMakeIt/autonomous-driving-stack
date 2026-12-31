"""Bake calibrated keyframes, static visibility and a measured ground surface for FreeView."""
import argparse
import json
import shutil
import struct
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

if __package__:
    from . import facade_texture
    from .ground_texture import bake, subdivisions
    from .dataset import load_registration, observations
    from .quality import unpack
    from .refine_actors import Recording
    from .refine_geometry import groups
    from .refine_overhead import refine
    from .scene import render
    from .vehicle_textures import PIXEL
else:
    import facade_texture
    from ground_texture import bake, subdivisions
    from dataset import load_registration, observations
    from quality import unpack
    from refine_actors import Recording
    from refine_geometry import groups
    from refine_overhead import refine
    from scene import render
    from vehicle_textures import PIXEL


W, H = 800, 450
MAX_VIEWS = 288
CELL = .20


def choose(keys, poses, spacing):
    """Retain distinct training exposures as the rig moves or turns in place."""
    last, selected = {}, []
    for j, (frame, lens, stamp) in enumerate(keys):
        if lens in last:
            prev, seen = last[lens]
            distance = np.linalg.norm(poses[frame, :, 3]-poses[prev, :, 3])
            cosine = poses[frame, :, 0] @ poses[prev, :, 0]
            if stamp == seen or (distance < spacing and cosine > .98):
                continue
        last[lens] = frame, stamp
        selected.append(j)
    if not 0 < len(selected) <= MAX_VIEWS:
        raise ValueError('Expected 1..288 keyframe cameras, adjust --spacing or split the route')
    return selected


def map_surfaces(samples, route, height):
    """Robust local height interpolant for texture coordinates only, never for navigation."""
    lo = np.floor((route[:, :2].min(0)-24)/CELL)*CELL
    size = np.ceil((route[:, :2].max(0)+24-lo)/CELL).astype(int)
    if np.prod(size, dtype=float) > 8_000_000:
        raise ValueError('Ground map too large, split the route')
    dist, idx = cKDTree(route[:, :2]).query(samples[:, :2], workers=4)
    delta = samples[:, 2]-route[idx, 2]+height
    points = samples[(dist < 22) & (delta > -.55) & (delta < .55), :3]
    if not len(points):
        raise ValueError('No road measurements near the trajectory')
    cells = np.rint((points[:, :2]-lo)/CELL).astype(int)
    ids = cells[:, 1]*size[0]+cells[:, 0]
    # A low quantile rejects tires and vertical structures in mixed cells.
    order = np.lexsort((points[:, 2], ids))
    keys, first, counts = np.unique(ids[order], return_index=True, return_counts=True)
    z = points[order[first+(counts-1)//3], 2]
    field = np.zeros((size[1], size[0], 2), np.float32)
    nodes = field.reshape(-1, 2)
    nodes[keys, 0] = z
    nodes[keys, 1] = 1
    # A second, robust pass avoids spreading curb heights onto the road.
    for sigma in (2., 1.2):
        smooth = cv2.GaussianBlur(field, (11, 11), sigma)
        value = smooth[..., 0]/smooth[..., 1].clip(1.e-5)
        support = 1/(1+((z-value.ravel()[keys])/.085)**2)
        nodes[keys, 0] = z*support
        nodes[keys, 1] = support
    walls = facade_texture.candidates(samples, dist, delta-height)
    return lo, np.where(smooth[..., 1] >= .09, value, np.nan).astype('<f4'), walls


def pack_view(image, mask, depth, alpha):
    """Depth 65535 is an unobstructed distant ray. Zero rejects moving or ambiguous samples."""
    valid = cv2.erode(mask.astype('uint8'), np.ones((5, 5), np.uint8)) > 0
    visible = (alpha > .55) & (depth > 1.) & (depth < 65.)
    # A narrow support can be semi-transparent even when the source image
    # contains a solid object. Do not duplicate such edges in the far layer.
    blocker = ((alpha > .055) & (depth < 60)).astype(np.uint8)
    far = cv2.dilate(blocker, np.ones((17, 17), np.uint8)) == 0
    distant = valid & far & ~visible
    pixels = np.zeros(depth.shape, PIXEL)
    # Compensate for resampling twice at subpixel locations. Restrict the
    # detail boost to valid samples away from the boundary of a moving mask.
    low = cv2.GaussianBlur(image, (7, 7), 1.1)
    detail = np.clip(.65*(image.astype(np.float32)-low), -15, 15)
    interior = cv2.erode(valid.astype(np.uint8), np.ones((7, 7), np.uint8))
    pixels['bgr'] = np.clip(np.rint(image+interior[..., None]*detail), 0, 255)[:, :, ::-1]
    weight = np.clip((alpha-.55)/.4, 0., 1.)
    # Reject background samples just behind a foreground edge. Keep the
    # foreground visible even for narrow structures like poles and branches.
    nearest = cv2.erode(np.where(visible, depth, 1000.).astype(np.float32), np.ones((5, 5), np.uint8))
    weight *= np.clip(1.8-(depth-nearest)/(.22+.08*depth), 0., 1.)
    active = valid & visible
    pixels['depth_mm'][active] = np.rint(1000*depth[active])
    pixels['confidence'][active] = np.rint(255*weight[active])
    pixels['depth_mm'][distant] = 65535
    edge = cv2.distanceTransform(distant.astype('uint8'), cv2.DIST_L2, cv2.DIST_MASK_3)
    pixels['confidence'][distant] = np.rint(255*np.clip(.18+edge[distant]/13, 0, 1))
    return pixels


@torch.no_grad()
def render_pages(cloud, train, selected, names, pages):
    static = unpack(cloud.data[:cloud.offset])
    for i, j in enumerate(selected):
        k, view, rgb, mask, _ = train[j]
        if names[i] == 'CAM_BACK':
            # Exclude the visible rear bodywork on the nuScenes camera rig.
            mask = mask.copy()
            mask[int(.89*H):] = 0
        _, z, alpha = render(static, k, view, W, H)
        pages[i] = pack_view(rgb, mask, z.cpu().numpy(), alpha.cpu().numpy())


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scene', 'model', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--holdout', type=int, default=10)
    parser.add_argument('--spacing', type=float, default=3.)
    parser.add_argument('--registration', type=Path, help='V10.6 camera corrections for training exposures')
    parser.add_argument('--refine-overhead', action='store_true',
                        help='Also save display.rvgs with thin overhead structures refitted against local backgrounds')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    start = time.perf_counter()
    model = Recording(args.model, allow_aligned=True)
    model.check_holdout(args.holdout)
    registration = load_registration(args.registration, args.scene, model, args.holdout)
    frames = json.loads((args.scene/'cameras.json').read_text())['frames']
    poses = np.loadtxt(args.scene/'poses.csv', ndmin=2)[:, 1:].reshape(-1, 3, 4)
    if (not model.aligned or not 2 <= args.holdout <= len(frames) or not 0 < args.spacing < 100
            or model.times.tolist() != [f['lidar_timestamp']*1000 for f in frames] or len(poses) != len(frames)):
        parser.error('Check scene clock, RVGS v3 model, holdout and spacing')
    offsets = -model.poses[:, 0, 2]
    poses[:, 2, 3] += offsets
    keys = groups(frames, args.holdout)
    selected = choose(keys, poses, args.spacing)
    samples, train, test = observations(args.scene, 2, len(frames), args.holdout, exclude_repeats=True,
                                        align_masks=True, height_offsets=offsets, registration=registration)
    if len(train) != len(keys):
        raise ValueError('Mismatched training exposures')
    lo, ground, walls = map_surfaces(samples, poses[:, :, 3], frames[0]['lidar_translation'][2])
    del samples, test
    cloud = model.cloud()
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out/'surfaces.bin'
    cameras = [train[j][:2] for j in selected]
    names = [keys[j][1] for j in selected]
    with path.open('xb') as out:
        out.write(struct.pack('<8s10I3f', b'RVST0001', len(frames), len(model.ids), len(selected),
                              W, H, ground.shape[1], ground.shape[0], subdivisions(ground), 0, 0, *lo, CELL))
        model.times.tofile(out)
        offsets.astype('<f4').tofile(out)
        ground.tofile(out)
        for j in selected:
            k, view = train[j][:2]
            eye = -view[:3, :3].T @ view[:3, 3]
            out.write(struct.pack('<I16f', keys[j][0], *(k @ view[:3]).ravel(), *eye, k[0, 0]))
        offset = out.tell()
    pages = np.memmap(path, PIXEL, 'r+', offset, (len(selected), H, W))
    render_pages(cloud, train, selected, names, pages)
    texture, road = bake(ground, lo, CELL, cameras, names, pages)
    overhead = None
    if args.refine_overhead:
        overhead = refine(model, cloud, poses[:, :, 3], args.scene, frames, train, keys,
                          road.get('rotation_rad', {}))
        if overhead['accepted']:
            model.save(args.out/'display.rvgs', cloud, static=True)
            render_pages(cloud, train, selected, names, pages)
        else:
            shutil.copyfile(args.model, args.out/'display.rvgs')
    del cloud, train
    headers, details, facades = facade_texture.bake(walls, poses[:, :, 3], cameras, names, pages,
                                                    road.get('rotation_rad', {}))
    distant = np.count_nonzero(pages['depth_mm'] == 65535)
    visible = np.count_nonzero(pages['confidence'])
    pages.flush()
    del pages
    with path.open('r+b') as out:
        out.seek(40)
        out.write(struct.pack('<2I', facades['planes'], facades['texels']))
        out.seek(0, 2)
        texture.tofile(out)
        out.write(headers)
        for detail in details:
            detail.tofile(out)
    info = dict(holdout=args.holdout, train_views=len(keys), views=len(selected), spacing_m=args.spacing,
                visible=int(visible-distant), distant=int(distant), ground_cells=int(np.isfinite(ground).sum()),
                ground=road, overhead=overhead, facades=facades, bytes=path.stat().st_size,
                seconds=round(time.perf_counter()-start, 2))
    if registration is not None:
        info['registration'] = str(args.registration)
    (args.out/'metrics.json').write_text(json.dumps(info, indent=2, allow_nan=False)+'\n')
    print(info)


if __name__ == '__main__':
    main()
