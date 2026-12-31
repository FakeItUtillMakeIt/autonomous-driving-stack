"""V10.5 static-only detail pass on aligned RVGS v3, with the existing environment frozen."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import multiview
from .dataset import corridor, load_registration
from .joint import step, structure_loss
from .joint_views import Environment, views
from .quality import unpack
from .refine_actors import Recording
from .scene import export_ply


class Detail:
    """Accumulate visible patch errors for one pass over distinct training exposures."""
    def __init__(self, cloud, collect=True, enabled=None):
        self.n = cloud.offset
        self.enabled = enabled
        self.collect = collect
        self.error = cloud.count.new_zeros(self.n)
        self.support = cloud.count.new_zeros(self.n)

    @torch.no_grad()
    def observe(self, idx, xyz, projection, error, z, alpha, valid):
        h, w = error.shape
        uvz = xyz @ projection[:, :3].T+projection[:, 3]
        u, v, d = uvz.unbind(1)
        inside = ((idx < self.n) & (d > 1.) & (u >= 0) & (v >= 0) &
                  (u < w*d) & (v < h*d))
        rows = idx[inside]
        x = (u[inside]/d[inside]).long().clamp_max(w-1)
        y = (v[inside]/d[inside]).long().clamp_max(h-1)
        depth = z[y, x]
        visible = (valid[y, x] & (alpha[y, x] > .65) &
                   ((d[inside]-depth).abs() < .12+.025*depth))
        patch = F.avg_pool2d(error[None], 5, 1, 2, count_include_pad=False)[0]
        rows = rows[visible]
        self.support[rows] += 1
        self.error[rows] += patch[y[visible], x[visible]].clamp_max(.35)

    def loss(self, image, alpha, z, target, depth, layer, item, idx, xyz, projection):
        # Keep moving objects in depth sorting, but suppress their gradients into static surfaces.
        valid = F.max_pool2d((layer > 0).float()[None], 21, 1, 10)[0] == 0
        if item.camera == 'CAM_BACK':
            valid[int(.89*len(valid)):] = False
        diff = torch.where(valid[..., None], image-target, 0.)
        error = diff.abs().mean(2)
        if self.collect:
            self.observe(idx, xyz, projection, error, z, alpha, valid)
        hits = (depth > 0) & valid
        weights = valid.float()+hits.float()
        mse = diff.square().mean(2)
        color = ((error+2*mse)*weights).sum()/weights.sum().clamp_min(1)
        geometry = ((z-depth).abs()/(depth+.5)).clamp_max(.5)+.15*(1-alpha)
        measured = ((2*mse+.85*geometry)*hits).sum()/hits.sum().clamp_min(1)
        return .8*color+.2*structure_loss(target+diff, target)+measured

    @torch.no_grad()
    def split(self, model, cloud, budget):
        self.collect = False
        seen = self.support
        mean = self.error/seen.clamp_min(1)
        width = cloud.data[:self.n, 9].exp()
        opacity = cloud.data[:self.n, 10].sigmoid()
        eligible = ((seen >= 4) & (mean > .035) & (width > .035) & (opacity > .32)
                    & (cloud.count[:self.n] > 0))
        # Reward repeated errors. Cap the influence of oversampled near surfaces.
        rank = mean*width.clamp_max(.16).sqrt()*seen.clamp_max(16).sqrt()
        values, rows = (rank*eligible).topk(min(budget, self.n))
        chosen = rows[values > 0]
        if len(chosen):
            source, _ = model.split_rows(cloud, chosen, torch.arange(len(cloud.ids), device=rows.device))
            if self.enabled is not None:
                self.enabled = self.enabled[torch.as_tensor(source, device=rows.device)]
        return dict(eligible=int(eligible.sum()), split=len(chosen),
                    mean_error=float(mean[chosen].mean()) if len(chosen) else None)


def elevated(scene, model, n, threshold):
    route = np.loadtxt(scene/'poses.csv')[:, 1:].reshape(-1, 3, 4)[:, :, 3].copy()
    route[:, 2] -= model.poses[:, 0, 2]
    _, height = corridor(model.geom[:n], route)
    enabled = np.zeros(len(model.ids), dtype=bool)
    enabled[:n] = height >= threshold
    if not enabled.any():
        raise ValueError('No static Gaussians above this height')
    return enabled


def train(args):
    start = time.perf_counter()
    cv2.setNumThreads(1)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    model = Recording(args.model, allow_aligned=True)
    initial = int(np.searchsorted(model.ids, 1))
    if (not model.aligned or not initial or not 2 <= args.holdout <= len(model.times)
            or len(model.ids)+args.stereo_budget+args.split_budget > 10_000_000):
        raise ValueError('Check aligned input, holdout and total RVGS capacity')
    model.check_holdout(args.holdout)
    registration = load_registration(args.registration, args.scene, model, args.holdout)
    env = Environment(args.environment, model.times, args.holdout)
    for color in env.colors:
        color.requires_grad_(False)
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(stage=105, initial_static=initial, holdout=args.holdout, epochs=args.epochs,
                  stereo_budget=args.stereo_budget, split_budget=args.split_budget, rate=args.rate)
    if args.stereo_budget:
        images, seeds, info = multiview.extract(args.scene, model, args.out, args.holdout, 2, args.stereo_budget,
                                                registration=registration)
        del images
        if len(seeds):
            multiview.add_layer(model, seeds)
        report['stereo'] = info
    if registration is not None:
        report.update(stage=106, registration=str(args.registration))
    items = list(views(args.scene, model, args.holdout, held=False, registration=registration))
    if not items:
        raise ValueError('Empty training partition')
    cloud = model.cloud()
    # Preserve the aligned geometry while allowing appearance to adapt.
    cloud.rates[:11] *= .35
    enabled = None
    if args.min_height is not None:
        mask = elevated(args.scene, model, cloud.offset, args.min_height)
        enabled = torch.as_tensor(mask, device=cloud.ids.device)
        report.update(min_height=args.min_height, eligible_static=int(mask.sum()))
    detail = Detail(cloud, collect=args.split_budget > 0, enabled=enabled)
    report.update(train_views=len(items), dynamic=len(model.ids)-cloud.offset)
    print(report, flush=True)
    for epoch in range(args.epochs):
        total = 0.
        for i, j in enumerate(rng.permutation(len(items))):
            progress = (epoch+i/len(items))/args.epochs
            total = total+step(model, cloud, env, None, items[j], args.rate*(.1**progress), detail=detail)
            if (i+1) % 250 == 0:
                print(epoch+1, i+1, round(float(total)/(i+1), 6), time.perf_counter()-start, flush=True)
        if not torch.isfinite(total):
            raise ValueError('Non-finite static loss')
        if detail.collect:
            report['refinement'] = detail.split(model, cloud, args.split_budget)
            print(report['refinement'], flush=True)
    report['updated'] = model.save(args.out/'detail.rvgs', cloud, static=True)
    export_ply(unpack(cloud.data[:cloud.offset]), args.out/'scene.ply')
    report.update(static=cloud.offset, seconds=time.perf_counter()-start,
                  peak_mib=torch.cuda.max_memory_allocated()/2**20)
    (args.out/'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scene', 'model', 'environment', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--holdout', type=int, default=10)
    parser.add_argument('--registration', type=Path, help='V10.6 camera corrections for training exposures')
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--stereo-budget', type=int, default=0)
    parser.add_argument('--split-budget', type=int, default=0, help='Optional split limit after epoch one')
    parser.add_argument('--min-height', type=float, help='Freeze static rows below this height above the LiDAR route (m)')
    parser.add_argument('--rate', type=float, default=.4)
    args = parser.parse_args()
    if not 0 < args.rate <= 2 or (args.min_height is not None and not np.isfinite(args.min_height)):
        parser.error('Check rate and height')
    if args.epochs < 1 or args.split_budget < 0 or (args.split_budget and args.epochs < 2):
        parser.error('Splitting requires at least two epochs and a nonnegative budget')
    if args.stereo_budget != 0 and args.stereo_budget < 12:
        parser.error('Stereo budget must be zero or at least 12')
    train(args)
