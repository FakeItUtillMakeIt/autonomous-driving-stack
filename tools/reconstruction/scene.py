"""Fit static LiDAR-anchored Gaussians and render matched RealityView cameras."""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from gsplat import rasterization
from gsplat.exporter import export_splats
from torch.nn.functional import normalize

if __package__:
    from .dataset import observations, seed_cloud
else:
    from dataset import observations, seed_cloud


def gpu(x):
    return torch.as_tensor(x, dtype=torch.float32, device='cuda')


def initial(samples, budget, rng):
    cloud, normal, radius = seed_cloud(samples, budget, rng)
    xyz, rgb = cloud[:, :3], cloud[:, 3:]
    nx, ny, nz = normal.T
    # Rotate local z onto the plane normal, wxyz convention.
    q = np.stack((1+nz, -ny, nx, np.zeros_like(nx)), 1)
    scale = np.stack((radius, radius, radius*.23), 1)
    params = {'xyz': gpu(xyz), 'log_scale': gpu(np.log(scale)), 'quat': normalize(gpu(q)),
                  'opacity': gpu(np.full(len(xyz), .5)), 'dc': gpu((rgb-.5)/.28209479),
                  'sh': gpu(np.zeros((len(xyz), 3, 3)))}
    return params, gpu(xyz.copy()), gpu(normal)


def rotate(xyz, q):
    v = q[:, 1:]
    cross = 2*torch.linalg.cross(v, xyz)
    return xyz+q[:, :1]*cross+torch.linalg.cross(v, cross)


def compose(a, b):
    av, bv = a[:, 1:], b[:, 1:]
    return torch.cat((a[:, :1]*b[:, :1]-(av*bv).sum(1, keepdim=True),
                      a[:, :1]*bv+b[:, :1]*av+torch.linalg.cross(av, bv)), dim=1)


def place(xyz, q, t):
    if t.shape[1] == 7:
        return rotate(xyz, t[:, 3:])+t[:, :3], compose(t[:, 3:], q)
    # Object yaw is supplied by interpolated annotations, not an online prediction.
    c, s = t[:, 3], t[:, 4]
    x, y, z = xyz.unbind(1)
    world = torch.stack((c*x-s*y, s*x+c*y, z), 1)+t[:, :3]
    half = .5*torch.atan2(s, c)
    a, b = half.cos(), half.sin()
    w, x, y, z = q.unbind(1)
    rot = torch.stack((a*w-b*z, a*x-b*y, a*y+b*x, a*z+b*w), 1)
    return world, rot


def frame_model(p, frame=None):
    """Static-only evaluation or a world-space snapshot with present moving instances."""
    if 'ids' not in p:
        return p
    ids = p['ids']
    keep = ids == 0
    if frame is not None:
        table = p['replay'][frame]
        keep = (table[:, 3:].abs().sum(1) > 0)[ids]
    model = {key: p[key][keep] for key in ('xyz', 'quat', 'log_scale', 'opacity', 'dc', 'sh')}
    if frame is not None:
        model['xyz'], model['quat'] = place(model['xyz'], model['quat'], table[ids[keep]])
    return model


def export_ply(model, path):
    export_splats(model['xyz'], model['log_scale'], model['quat'], model['opacity'],
                  model['dc'][:, None], model['sh'], save_to=str(path))


def render(p, intrinsic, view, w, h):
    colors = torch.cat((p['dc'][:, None], p['sh']), dim=1)
    degree = math.isqrt(colors.shape[1])-1
    if (degree+1)**2 != colors.shape[1]:
        raise ValueError("Invalid spherical harmonic coefficient count")
    data, alpha, _ = rasterization(p['xyz'], normalize(p['quat']), p['log_scale'].exp(),
                                   p['opacity'].sigmoid(), colors, gpu(view)[None], gpu(intrinsic)[None],
                                   w, h, near_plane=.4, far_plane=65, sh_degree=degree, render_mode='RGB+ED')
    return data[0, :, :, :3], data[0, :, :, 3], alpha[0, :, :, 0]


def evaluate_view(p, item):
    k, view, rgb, mask, depth = item
    img, z, a = render(p, k, view, rgb.shape[1], rgb.shape[0])
    valid = gpu(mask)
    depth = gpu(depth)
    err = img-gpu(rgb)/255.
    return err, z, a, depth, valid


@torch.no_grad()
def score(p, test):
    totals = []
    for item in test:
        err, z, alpha, depth, mask = evaluate_view(p, item)
        # Fixed measured support. Missing coverage counts against RGB metrics.
        valid = (depth > 0) & (mask > 0)
        seen = valid & (alpha > .7)
        totals.append(torch.stack((valid.sum(), seen.sum(), (err.square().mean(2)*valid).sum(),
                                   ((depth-z).abs()*seen).sum())))
    n, hits, sse, dz = torch.stack(totals).sum(0).tolist()
    if not n or not hits:
        raise ValueError('No supported holdout pixels')
    return {'samples': int(n), 'coverage': hits/n, 'psnr_db': float(-10*np.log10(max(sse/n, 1e-12))),
                'covered_depth_mae_m': dz/hits}


def optimizer(p):
    rates = {'xyz': .001, 'log_scale': .009, 'quat': .003, 'opacity': .025, 'dc': .014, 'sh': .002}
    return torch.optim.Adam([{'params': [tensor.requires_grad_()], 'lr': rates[k]}
                             for k, tensor in p.items()], fused=True)


@torch.no_grad()
def refine(p, anchors, normals, importance):
    # Split high-gradient surfels along a tangent, keeping the original LiDAR prior.
    keep = torch.where(p['opacity'].sigmoid() > .15)[0]
    if not len(keep):
        raise ValueError('All Gaussians pruned')
    candidates = keep[importance[keep] > 0]
    selected = candidates[importance[candidates].topk(min(len(keep)//8, len(candidates))).indices]
    direction = normalize(torch.linalg.cross(normals[selected], torch.randn_like(normals[selected])))
    offset = .4*p['log_scale'][selected, :1].exp()*direction
    p['xyz'][selected] -= offset
    p['log_scale'][selected, :2] -= .25
    ids = torch.cat((keep, selected))
    new = {k: v[ids].clone() for k, v in p.items()}
    new['xyz'][len(keep):] += 2*offset
    return new, anchors[ids], normals[ids]


def train(args):
    rng = np.random.default_rng(42)
    torch.manual_seed(42)
    samples, views, test = observations(args.scene, args.scale, args.frames, args.holdout)
    p, anchors, normals = initial(samples, args.budget, rng)
    opt = optimizer(p)
    stats = {'train_views': len(views), 'held_views': len(test), 'initial_count': len(anchors),
                 'initial': score(p, test), 'steps': args.steps, 'scale': args.scale, 'holdout': args.holdout}
    print(stats, flush=True)
    importance = torch.zeros_like(p['opacity'])
    for step in range(args.steps):
        if step % len(views) == 0:
            order = rng.permutation(len(views))
        item = views[order[step % len(views)]]
        opt.zero_grad(set_to_none=True)
        err, z, alpha, depth, valid = evaluate_view(p, item)
        support = valid*((alpha.detach() > .15) | (depth > 0))
        photo = (err.abs().mean(2)*support).sum()/support.sum().clamp_min(1)
        measured = (depth > 0).float()
        geom = ((((z-depth).abs()/(depth+.1)).clamp_max(.5)+.2*(1-alpha))*measured).sum()
        delta = p['xyz']-anchors
        drift = delta.square().sum(1) + 5*(delta*normals).sum(1).square()
        loss = photo + .3*geom/measured.sum().clamp_min(1) + 2*drift.mean() + .005*p['sh'].square().mean()
        loss.backward()
        importance.add_(p['xyz'].grad.norm(dim=1))
        opt.step()
        with torch.no_grad():
            p['log_scale'].clamp_(-5.5, -1.2)
            p['xyz'].copy_(anchors+(p['xyz']-anchors).clamp(-.08, .08))
        if step+1 == args.steps//2:
            p, anchors, normals = refine(p, anchors, normals, importance)
            importance = torch.zeros_like(p['opacity'])
            opt = optimizer(p)
        if step % 250 == 0:
            print(step, float(loss.detach()), flush=True)
    stats.update(final=score(p, test), final_count=len(anchors))
    if not all(torch.isfinite(v).all() for v in p.values()):
        raise ValueError('Non-finite scene')
    p = {k: v.detach().cpu() for k, v in p.items()}
    p['quat'] = normalize(p['quat'])
    frames = json.loads((args.scene/'cameras.json').read_text())['frames'][:args.frames]
    p['timestamps_ns'] = [frame['lidar_timestamp']*1000 for frame in frames]
    torch.save(p, args.out/'scene.pt')
    export_splats(p['xyz'], p['log_scale'], p['quat'], p['opacity'], p['dc'][:, None], p['sh'],
                  save_to=str(args.out/'scene.ply'))
    (args.out/'metrics.json').write_text(json.dumps(stats, indent=2, allow_nan=False))
    print(stats)


@torch.no_grad()
def layers(args):
    p = torch.load(args.model, map_location='cuda', weights_only=True)
    timestamps = p.pop('timestamps_ns')
    files = sorted(args.cameras.glob('*.json'), key=lambda f: int(f.stem))
    if not files:
        raise ValueError('No matched camera files')
    if args.snapshot is not None:
        if not 0 <= args.snapshot < len(files):
            raise ValueError('Snapshot index outside camera sequence')
        snapshot = frame_model(p, args.snapshot)
        export_ply({key: value.cpu() for key, value in snapshot.items()}, args.out/'snapshot.ply')
    coverage = []
    for index, file in enumerate(files):
        camera = json.loads(file.read_text())
        if camera['frame'] != index or int(file.stem) != index:
            raise ValueError('Nonconsecutive camera frames')
        if index >= len(timestamps) or camera['timestamp_ns'] != timestamps[index]:
            raise ValueError('Checkpoint and camera belong to different scans')
        w, h, f = camera['width'], camera['height'], camera['focal']
        k = [[f, 0, w/2], [0, f, h/2], [0, 0, 1]]
        view = np.eye(4)
        view[:3, :3] = np.diag([1, -1, 1]) @ np.reshape(camera['axes'], (3, 3))
        view[:3, 3] = -view[:3, :3] @ camera['eye']
        rgb, z, alpha = render(frame_model(p, index), k, view, w, h)
        rgba = torch.cat((rgb/alpha.clamp_min(.001)[:, :, None], alpha[:, :, None]), dim=2)
        image = (rgba.clamp(0, 1)*255).round().byte().cpu().numpy()
        depth = (z*1000).round().clamp(0, 65000).cpu().numpy().astype('uint16')
        coverage.append(float((image[:, :, 3] >= 180).mean()))
        if not (cv2.imwrite(str(args.out/f'{index}.png'), image[:, :, [2, 1, 0, 3]]) and
                cv2.imwrite(str(args.out/f'{index}.tiff'), depth)):
            raise OSError('Cannot write neural layers')
        (args.out/file.name).write_bytes(file.read_bytes())
    print(f'{len(files)} layers, mean high-alpha coverage {np.mean(coverage):.3f}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    fit = commands.add_parser('fit')
    fit.add_argument('scene', type=Path)
    fit.add_argument('--budget', type=int, default=240000)
    fit.add_argument('--scale', type=int, choices=(2, 4), default=4)
    fit.add_argument('--steps', type=int, default=3000)
    fit.add_argument('--frames', type=int)
    fit.add_argument('--holdout', type=int, default=10)
    draw = commands.add_parser('layers')
    draw.add_argument('model', type=Path)
    draw.add_argument('--snapshot', type=int, help='Save world PLY including visible actors at this frame')
    draw.add_argument('cameras', type=Path)
    for sub in (fit, draw):
        sub.add_argument('out', type=Path)
    args = parser.parse_args()
    if args.command == 'fit' and (args.steps < 2 or args.budget < 12 or args.holdout < 2 or
                                  (args.frames is not None and args.frames < args.holdout)):
        parser.error('Invalid optimization budget or holdout split')
    args.out.mkdir(parents=True, exist_ok=False)
    (train if args.command == 'fit' else layers)(args)


if __name__ == '__main__':
    main()
