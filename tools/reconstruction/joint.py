"""V10.1–10.3 offline joint refinement of aligned RVGS v3 scenes and RVENV001 skies."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .joint_views import Environment, ray_grid, views
from .layers import exposure_pose
from .quality import unpack, visible
from .refine_actors import Recording, Trajectory
from .scene import export_ply, gpu, place, render


def structure_loss(actual, target):
    """Differentiable local luminance SSIM. Use a box window for the training pass."""
    weights = actual.new_tensor([.299, .587, .114])
    x, y = actual @ weights, target @ weights
    means = F.avg_pool2d(torch.stack((x, y, x*x, y*y, x*y)), 7, stride=1)
    a, b, xx, yy, xy = means.unbind()
    luminance = (2*a*b+.01**2)/(a*a+b*b+.01**2)
    contrast = (2*(xy-a*b)+.03**2)/((xx+yy-a*a-b*b).clamp_min(0)+.03**2)
    return 1-(luminance*contrast).mean()


def objective(rgb, alpha, z, sky, target, depth, layer):
    image = rgb+(1-alpha[..., None])*sky
    hits = (depth > 0).float()
    moving = F.max_pool2d((layer > 0).float()[None], 11, stride=1, padding=5)[0]
    weight = 1+2*hits+3*moving
    color = ((image-target).abs().mean(2)*weight).sum()/weight.sum()
    geom = (((z-depth).abs()/(depth+.5)).clamp_max(.5)+.15*(1-alpha))*hits
    return .8*color+.2*structure_loss(image, target)+.45*geom.sum()/hits.sum().clamp_min(1)


def refine_table(trajectory, table, vehicle_ids, stamp):
    if trajectory is None or not len(vehicle_ids):
        return table, table.new_zeros(())
    pose, penalty = trajectory.at(table[vehicle_ids], vehicle_ids, stamp*1000)
    return table.index_copy(0, vehicle_ids, pose), penalty


@torch.no_grad()
def adapt(model, cloud, counts, budget):
    """Reallocate the static rows only. Preserve actor-local parameters and Adam state."""
    n = cloud.offset
    seen = cloud.count[:n]-counts[:n]
    alpha = cloud.data[:n, 10].sigmoid()
    widths = cloud.data[:n, 9].exp()
    prune = (seen >= 5) & (alpha < .08)
    kept = torch.where(~prune)[0]
    if not len(kept) or budget < n:
        raise ValueError('Expected static capacity at least as large as the input')
    eligible = (seen >= 5) & (alpha > .32) & (widths > .035)
    rank = cloud.importance[:n]*widths/seen.clamp_min(1).sqrt()
    scores, idx = (rank*eligible).topk(min(n//40, budget-len(kept)))
    chosen = idx[scores > 1.e-6]
    if len(chosen) or len(kept) != n:
        actors = torch.arange(n, len(cloud.ids), device=kept.device)
        model.split_rows(cloud, chosen, torch.cat((kept, actors)))
    cloud.importance.zero_()
    return dict(pruned=n-len(kept), split=len(chosen), static=cloud.offset)


def step(model, cloud, env, trajectory, item, rate, *, detail=None):
    k, view = gpu(item.k), gpu(item.view)
    h, w = item.depth.shape
    poses = exposure_pose(model.times, model.poses, item.frame, item.stamp)
    vehicles = np.flatnonzero((model.layers == 1) & poses[:, 3:].any(1))
    vehicles = torch.as_tensor(vehicles, device=k.device)
    table, penalty = refine_table(trajectory, gpu(poses), vehicles, item.stamp)
    idx = visible(cloud.data, cloud.ids, table, view, k, cloud.offset, w, h)
    if trajectory is None:
        # V10.1 retains the actors as depth-sorted occluders during background fitting.
        trainable = idx < cloud.offset
        if detail is not None and detail.enabled is not None:
            trainable &= detail.enabled[idx]
    else:
        trainable = (idx < cloud.offset) | torch.isin(cloud.ids[idx], vehicles)
    data = cloud.data[idx].requires_grad_()
    xyz, quat = place(data[:, :3], data[:, 3:7], table[cloud.ids[idx]])
    p = unpack(data)
    p.update(xyz=xyz, quat=quat)
    rgb, z, alpha = render(p, k, view, w, h)
    sky = env.sample(item.frame, ray_grid(k, view, w, h))
    target, depth, layer = gpu(item.rgb)/255, gpu(item.depth), gpu(item.layer)
    if detail is None:
        loss = objective(rgb, alpha, z, sky, target, depth, layer)
    else:
        loss = detail.loss(rgb+(1-alpha[..., None])*sky, alpha, z, target, depth, layer,
                           item, idx, xyz, k @ view[:3])
    delta = data[:, :3]-cloud.prior[idx, :3]
    normal = (delta*cloud.prior[idx, 3:]).sum(1)
    loss = loss+penalty+.5*(delta.square().sum(1)+3*normal.square()).mean()
    loss.backward()
    active = trainable & (data.grad.abs().amax(1) > 1.e-11)
    cloud.update(idx[active], data.grad[active], rate)
    return loss.detach()


def train(args):
    start = time.perf_counter()
    cv2.setNumThreads(1)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    model = Recording(args.model, allow_aligned=True)
    env = Environment(args.environment, model.times, args.holdout)
    train_views = list(views(args.scene, model, args.holdout, held=False))
    if not train_views:
        raise ValueError('Empty training partition')
    cloud = model.cloud()
    capacity = args.static_budget or cloud.offset
    if not cloud.offset <= capacity <= 10_000_000-(len(model.ids)-cloud.offset):
        raise ValueError('Invalid static budget')
    args.out.mkdir(exist_ok=False, parents=True)
    trajectory = Trajectory(model.times, len(model.layers)) if args.stage >= 102 else None
    sky_opt = torch.optim.Adam(env.colors, lr=.006, fused=True)
    report = dict(stage=args.stage, holdout=args.holdout, train_views=len(train_views),
                  steps=args.steps, initial_static=cloud.offset, capacity=capacity,
                  interval=args.interval, topology=[])
    print(report, flush=True)
    counts = cloud.count.clone()
    total = 0.
    for i in range(args.steps):
        at = i % len(train_views)
        if not at:
            order = rng.permutation(len(train_views))
        item = train_views[order[at]]
        sky_opt.zero_grad(set_to_none=True)
        if trajectory is not None:
            trajectory.optimizer.zero_grad(set_to_none=True)
        progress = (i+1)/args.steps
        rate = .42*(.2**progress)
        total = total+step(model, cloud, env, trajectory, item, rate)
        sky_opt.step()
        if trajectory is not None:
            trajectory.optimizer.step()
        if args.stage == 103 and (i+1) % args.interval == 0 and progress <= .8:
            event = adapt(model, cloud, counts, capacity)
            counts = cloud.count.clone()
            report['topology'].append(dict(step=i+1, **event))
            print(event, flush=True)
        if i == 0 or (i+1) % 250 == 0 or i+1 == args.steps:
            mean = float(total)/(i+1)
            if not np.isfinite(mean):
                raise ValueError('Non-finite joint loss')
            print(i+1, 'mean loss', round(mean, 6), 'seconds', round(time.perf_counter()-start, 2), flush=True)
    if trajectory is not None:
        model.poses, report['trajectory'] = trajectory.bake(model.poses, model.layers)
    report['updated'] = model.save(args.out/'joint.rvgs', cloud, joint=True)
    env.save(args.out/'environment.bin')
    export_ply(unpack(cloud.data[:cloud.offset]), args.out/'scene.ply')
    report.update(static=cloud.offset, total=len(model.ids), seconds=time.perf_counter()-start,
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
    (args.out/'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scene', 'model', 'environment', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--stage', type=int, choices=(101, 102, 103), default=103)
    parser.add_argument('--holdout', type=int, default=10)
    parser.add_argument('--steps', type=int, default=15000)
    parser.add_argument('--interval', type=int, default=500)
    parser.add_argument('--static-budget', type=int, help='Maximum static count, defaults to input count')
    args = parser.parse_args()
    if min(args.steps, args.interval) < 1 or (args.static_budget is not None and args.static_budget < 1):
        parser.error('Expected positive training steps, interval and budget')
    train(args)
