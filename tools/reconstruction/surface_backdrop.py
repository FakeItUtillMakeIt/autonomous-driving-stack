"""Export an optional display-only PLY with a fitted far-field Gaussian shell."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from gsplat import rasterization
from scipy.ndimage import distance_transform_edt

if __package__:
    from .dataset import observations
    from .quality import unpack
    from .refine_actors import Recording
    from .scene import export_ply, gpu
else:
    from dataset import observations
    from quality import unpack
    from refine_actors import Recording
    from scene import export_ply, gpu


WIDTH, HEIGHT = 1536, 256
PITCH = 2*np.pi/WIDTH
BOTTOM = -.25


def shell_bins(rays, eye, radius):
    """Intersect world rays with a sphere around the route, correcting for eye translation."""
    rays = rays/np.linalg.norm(rays, axis=1, keepdims=True)
    b = rays @ eye
    dist = np.sqrt(b*b+radius**2-eye@eye)-b
    x, y, z = (eye+dist[:, None]*rays).T
    u = np.floor((np.arctan2(y, x)+np.pi)/PITCH).astype(int) % WIDTH
    v = np.floor((np.arctan2(z, np.hypot(x, y))-BOTTOM)/PITCH).astype(int)
    valid = (v >= 0) & (v < HEIGHT)
    return (v*WIDTH+u)[valid], valid


def shell_colors(acc):
    # Preserve the azimuth seam. Only borrow nearby samples across sparse holes.
    pad = 32
    field = np.pad(acc.reshape(HEIGHT, WIDTH, 4), ((0, 0), (pad, pad), (0, 0)), mode='wrap')
    field = cv2.GaussianBlur(field, (7, 7), 1.1)
    if not (field[..., 3] >= .05).any():
        raise ValueError('No background observations')
    distance, nearest = distance_transform_edt(field[..., 3] < .05, return_indices=True)
    field = field[tuple(nearest)]
    rgb = field[:, :, :3]/np.maximum(field[:, :, 3:], 1.e-6)
    # No inferred surface outside a local angular neighborhood of measured colors.
    return rgb[:, pad:-pad].reshape(-1, 3), (distance[:, pad:-pad] < pad).ravel()


def shell(center, radius, colors, valid, channels):
    v, u = np.divmod(np.flatnonzero(valid), WIDTH)
    lon, lat = (u+.5)*PITCH-np.pi, (v+.5)*PITCH+BOTTOM
    x, y, z = np.cos(lon)*np.cos(lat), np.sin(lon)*np.cos(lat), np.sin(lat)
    n = len(x)
    q = np.stack([1+z, -y, x, np.zeros(n)], axis=1)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    scales = np.array([1., 1., .05])*PITCH*radius
    return dict(xyz=gpu(center+radius*np.stack([x, y, z], axis=1)), quat=gpu(q),
                log_scale=gpu(np.tile(np.log(scales), (n, 1))), dc=gpu((colors[valid]-.5)/.28209479),
                opacity=gpu(np.full(n, 3.5)), sh=gpu(np.zeros((n, channels, 3), np.float32)))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scene', 'model', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--holdout', type=int, default=10)
    args = parser.parse_args()
    if args.holdout < 2 or args.out.suffix != '.ply' or args.out.exists():
        parser.error('Choose a new .ply path and an interval >=2')
    cv2.setNumThreads(1)
    model = Recording(args.model, allow_aligned=True)
    model.check_holdout(args.holdout)
    frames = json.loads((args.scene/'cameras.json').read_text())['frames']
    if [f['lidar_timestamp']*1000 for f in frames] != model.times.tolist():
        raise ValueError('Model clock mismatch')
    route = np.loadtxt(args.scene/'poses.csv', ndmin=2)[:, [4, 8, 12]]
    offsets = -model.poses[:, 0, 2] if model.aligned else None
    if offsets is not None:
        route[:, 2] += offsets
    center = (route.max(0)+route.min(0))/2
    radius = max(180., 3*np.linalg.norm(route-center, axis=1).max())
    cloud = model.cloud()
    static = unpack(cloud.data[:cloud.offset])
    sh = torch.cat([static['dc'][:, None], static['sh']], 1)
    scales, opacity = static['log_scale'].exp(), static['opacity'].sigmoid()
    _, train, _ = observations(args.scene, 4, len(frames), args.holdout,
                               exclude_repeats=True, align_masks=True, height_offsets=offsets)
    acc = np.zeros((HEIGHT*WIDTH, 4), np.float32)
    for i, (k, view, photo, mask, _) in enumerate(train):
        rgb, alpha, _ = rasterization(static['xyz'], static['quat'], scales, opacity, sh,
                                      gpu(view)[None], gpu(k)[None], 400, 225,
                                      near_plane=.4, far_plane=2*radius, sh_degree=model.degree)
        t = 1-alpha[0, :, :, 0].cpu().numpy()
        y, x = np.nonzero((t > .55) & (mask > 0))
        if not len(x):
            continue
        residual = (photo[y, x]/255-rgb[0].cpu().numpy()[y, x])/t[y, x, None]
        rays = np.stack((x+.5, y+.5, np.ones(len(x))), axis=1) @ (np.linalg.inv(k).T @ view[:3, :3])
        eye = -view[:3, :3].T @ view[:3, 3]-center
        bins, valid = shell_bins(rays, eye, radius)
        weight = t[y, x][valid]**2
        samples = np.column_stack((residual[valid].clip(0, 1)*weight[:, None], weight))
        np.add.at(acc, bins, samples)
        if i % 200 == 0:
            print('background exposure', i, flush=True)
    colors, valid = shell_colors(acc)
    far = shell(center, radius, colors, valid, static['sh'].shape[1])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    export_ply({k: torch.cat((static[k], far[k])) for k in far}, args.out)
    print('static', len(static['xyz']), 'background', len(far['xyz']), 'radius', radius)


if __name__ == '__main__':
    main()
