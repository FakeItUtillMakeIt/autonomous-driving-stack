"""V10.4 fit exposure and time-local distant color without changing RVGS geometry."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .exposure import agreement, camera_order, constraints, solve
from .joint_views import Environment, ray_grid, views
from .layers import exposure_pose
from .quality import unpack, visible
from .refine_actors import Recording
from .scene import gpu, place, render


@torch.no_grad()
def collect(model, items, names, gains):
    """Cache a sparse sample of distant rays. Keep the foreground compositing term fixed."""
    cloud = model.cloud()
    samples = []
    for item in items:
        k, view = gpu(item.k), gpu(item.view)
        h, w = item.depth.shape
        table = gpu(exposure_pose(model.times, model.poses, item.frame, item.stamp))
        idx = visible(cloud.data, cloud.ids, table, view, k, cloud.offset, w, h)
        data = cloud.data[idx]
        p = unpack(data)
        p['xyz'], p['quat'] = place(data[:, :3], data[:, 3:7], table[cloud.ids[idx]])
        rgb, _, alpha = render(p, k, view, w, h)
        grid = ray_grid(k, view, w, h)[0]
        # Do not associate nearby moving silhouettes or bodywork with the sky.
        dynamic = F.max_pool2d((gpu(item.layer) > 0).float()[None], 15, stride=1, padding=7)[0]
        valid = (alpha < .75) & (grid[..., 1].abs() < .99) & (dynamic == 0) & (gpu(item.depth) == 0)
        if item.camera == 'CAM_BACK':
            valid[int(.89*h):] = False
        y, x = torch.where(valid)
        if not len(x):
            continue
        y, x = y[::4], x[::4]
        gain = gpu(gains[item.frame, names.index(item.camera)])
        target = gpu(item.rgb)[y, x]/255
        # Retain saturated whites. Apply a partial correction in the transition to
        # the existing, fixed Gaussian colors.
        mix = (1-target.amax(1, keepdim=True)).mul(4).clamp(0, 1)
        target *= 1+.5*(gain-1)*mix
        samples.append((item.frame, grid[y, x][None, None], (1-alpha[y, x])[:, None],
                        target-rgb[y, x]))
    if not samples:
        raise ValueError('No supported distant rays')
    return samples


def regularize(colors, confidence, reference):
    """Suppress chromatic noise and temporal differences only at compatible directions."""
    chroma = colors-colors.mean(1, keepdim=True)
    local = F.avg_pool2d(F.pad(chroma, (1, 1, 0, 0), mode='circular'), 3, stride=1)
    spatial = ((chroma[:, :, 1:-1]-local).abs()*confidence[:, :, 1:-1]).mean()
    change = (reference[1:]-reference[:-1]).abs().mean(1, keepdim=True)
    shared = confidence[1:]*confidence[:-1]*(1-change/.12).clamp_min(0)
    temporal = ((colors[1:]-colors[:-1]).abs()*shared).mean()
    return .08*spatial+.04*temporal+.03*(colors-reference).square().mean()


def fit(env, samples, epochs):
    reference = torch.stack(env.colors).detach()
    opt = torch.optim.Adam(env.colors, lr=.016, fused=True)
    pixels = sum(len(t) for _, _, _, t in samples)
    losses = []
    for epoch in range(epochs):
        opt.zero_grad(set_to_none=True)
        total = 0.
        for frame, grid, transmittance, residual in samples:
            error = transmittance*env.sample(frame, grid)[0]-residual
            loss = (error.square()+.025**2).sqrt().sum()/(3*pixels)
            loss.backward()
            total += loss.detach()
        prior = regularize(torch.stack(env.colors), env.confidence, reference)
        prior.backward()
        opt.step()
        with torch.no_grad():
            for i, color in enumerate(env.colors):
                color.clamp_(0, 1)
                color.copy_(torch.where(env.confidence[i] > 0, color, reference[i]))
        losses.append(float(total))
        print(epoch+1, losses[-1], flush=True)
    return dict(rays=pixels, losses=losses)


def run(args):
    start = time.perf_counter()
    cv2.setNumThreads(1)
    model = Recording(args.model, allow_aligned=True)
    frames = json.loads((args.scene/'cameras.json').read_text())['frames']
    names = camera_order(frames)
    env = Environment(args.environment, model.times, args.holdout)
    args.out.mkdir(parents=True, exist_ok=False)
    train = list(views(args.scene, model, args.holdout, held=False))
    pairs = list(constraints(train, names))
    if not any(a//6 == b//6 for a, b, _, _ in pairs):
        raise ValueError('No overlapping static camera observations')
    gains = solve(model.times, pairs)
    info = dict(stage=104, holdout=args.holdout, order=names, exposures=len(train), constraints=len(pairs),
                gain_range=[float(gains.min()), float(gains.max())])
    print(info, flush=True)
    if args.epochs:
        samples = collect(model, train, names, gains)
        info.update(fit(env, samples, args.epochs))
    del train
    # The held exposures are read only after all fitting is complete.
    test = list(constraints(views(args.scene, model, args.holdout, held=True), names))
    original = np.broadcast_to(env.gains, gains.shape)
    info['held_overlap'] = dict(raw=agreement(test, np.ones_like(gains)),
                                fixed=agreement(test, original), fitted=agreement(test, gains))
    env.gains = gains
    env.save(args.out/'environment.bin')
    info.update(seconds=time.perf_counter()-start, peak_mib=torch.cuda.max_memory_allocated()/2**20)
    (args.out/'metrics.json').write_text(json.dumps(info, indent=2, allow_nan=False)+'\n')
    print(info)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scene', 'model', 'environment', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--holdout', type=int, default=10)
    parser.add_argument('--epochs', type=int, default=12, help='Use 0 for camera calibration only')
    args = parser.parse_args()
    if args.epochs < 0:
        parser.error('Expected nonnegative epochs')
    run(args)
