"""V7.1 offline multi-resolution fitting with independent rigid object coordinates."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from gsplat import rasterization
from gsplat.exporter import export_splats
from torch.nn.functional import normalize

if __package__:
    from .scene import gpu, rotate, initial, place
else:
    from scene import gpu, rotate, initial, place


def seed(cache, budget, degree, rng):
    samples = np.load(cache/'samples.npy', mmap_mode='r')
    # Randomize representatives, then deduplicate using a 5 cm voxel and actor ID.
    # Limit the working set for a long capture. All scans still supervise training.
    rows = samples[rng.choice(len(samples), min(len(samples), 4000000), replace=False)]
    cells = np.floor(rows[:, :3]*20).astype(np.int64)
    if np.any(abs(cells) >= 32768):
        raise ValueError('Seed cloud outside supported local range')
    keys = rows[:, 6].astype(np.int64)
    for axis in cells.T:
        keys = (keys << 16) | (axis+32768)
    rows = rows[np.unique(keys, return_index=True)[1]]
    parts, labels = [], []
    for tid in np.unique(rows[:, 6]):
        subset = rows[rows[:, 6] == tid, :6]
        if len(subset) < 12:
            continue
        # Oversample actors to retain small vehicles and pedestrians.
        n = budget if tid == 0 else min(4000, len(subset))
        p, anchors, normals = initial(subset, n, rng)
        parts.append(torch.cat([anchors, normals, p['xyz'], p['quat'], p['log_scale'],
                                p['opacity'][:, None], p['dc']], dim=1))
        labels.extend([int(tid)]*len(anchors))
    data = torch.cat(parts)
    ids = torch.tensor(labels, device='cuda')
    rest = data.new_zeros((len(ids), 3*((degree+1)**2-1)))
    return torch.cat((data[:, 6:], rest), 1), data[:, :6].contiguous(), ids


def unpack(data):
    return {'xyz': data[:, :3], 'quat': normalize(data[:, 3:7]), 'log_scale': data[:, 7:10],
            'opacity': data[:, 10], 'dc': data[:, 11:14], 'sh': data[:, 14:].reshape(len(data), -1, 3)}


def corrected(view, raw):
    # Camera-local bounded pose residual, identity at zero. Only training views have residuals.
    delta = raw.tanh()
    angles = delta[3:]*.004
    x, y, z = angles.unbind()
    zero = x*0
    skew = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero]).reshape(3, 3)
    eye = torch.eye(3, device=view.device)
    rotation = eye+skew+.5*(skew@skew)
    t = torch.cat((rotation, .04*delta[:3, None]), dim=1)
    return torch.cat((t@view, view[3:]), 0)


class Capture:
    def __init__(self, path):
        self.info = json.loads((path/'capture.json').read_text())
        self.images = np.load(path/'rgb.npy', mmap_mode='r')
        self.views = gpu(np.load(path/'views.npy'))
        self.objects = gpu(np.load(path/'objects.npy'))
        self.intrinsics = np.load(path/'intrinsics.npy')
        self.points = [np.load(path/f'{i}.npy') for i in range(len(self.views))]

    def sample(self, i, scale, rng, full=False):
        k = self.intrinsics[i].copy()
        image = self.images[i]
        native_h, native_w = image.shape[:2]
        w, h = native_w//2, native_h//2
        if full:
            if scale != 1:
                raise ValueError("Full-frame training requires native scale")
            w, h = native_w, native_h
            x = y = 0
        elif scale == 1:
            x, y = rng.integers([native_w-w+1, native_h-h+1])
            image = np.ascontiguousarray(image[y:y+h, x:x+w])
        else:
            x = y = 0
            image = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
        k[:2] /= scale
        k[:2, 2] -= [x, y]
        hits = self.points[i]
        u, v = hits[:, :2].astype(np.int32).T//scale
        u, v = u-x, v-y
        valid = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        if full:
            # Project sparse hits on device to avoid copying a dense native depth map.
            depth = torch.full((h*w,), 100., device=self.views.device)
            idx = torch.as_tensor(v[valid]*w+u[valid], device=depth.device, dtype=torch.long)
            depth.scatter_reduce_(0, idx, gpu(hits[valid, 2]), reduce='amin')
            depth.masked_fill_(depth == 100, 0)
            return gpu(k), torch.as_tensor(image.copy(), device=depth.device).float()/255, depth.view(h, w)
        depth = np.full((h, w), 100., np.float32)
        np.minimum.at(depth, (v[valid], u[valid]), hits[valid, 2])
        depth[depth == 100] = 0
        return gpu(k), gpu(image)/255, gpu(depth)


@torch.no_grad()
def visible(points, ids, objects, view, k, offset, width=800, height=450):
    xyz = points[:, :3].contiguous()
    t = objects[ids[offset:]]
    if t.shape[1] == 7:
        xyz[offset:] = rotate(xyz[offset:], t[:, 3:])+t[:, :3]
    else:
        c, s = t[:, 3], t[:, 4]
        x, y, z = xyz[offset:].unbind(1)
        xyz[offset:] = torch.stack((c*x-s*y, s*x+c*y, z), 1)+t[:, :3]
    p = k @ view[:3]
    u, v, z = (xyz @ p[:, :3].T+p[:, 3]).unbind(1)
    margin = k[0, 0]*.7
    keep = ((z > .25) & (z < 65) & (u > -margin) & (v > -margin) &
            (u < width*z+margin) & (v < height*z+margin))
    keep[offset:] &= t[:, 3:].abs().sum(1) > 0
    return torch.where(keep)[0]


class Cloud:
    def __init__(self, data, prior, ids):
        self.data, self.prior, self.ids = data, prior, ids
        self.offset = int((ids == 0).sum())
        self.first, self.second = torch.zeros_like(data), torch.zeros_like(data)
        self.importance = torch.zeros_like(data[:, 0])
        self.count = torch.zeros_like(self.importance)
        self.rates = gpu([.001]*3+[.003]*4+[.013]*3+[.022]+[.017]*3+[.002]*(data.shape[1]-14))

    @torch.no_grad()
    def update(self, index, grad, lr):
        # Adam moments and bias correction advance only for frustum-selected entries.
        self.count[index] += 1
        self.importance[index] += grad[:, :3].norm(dim=1)
        t = self.count[index, None]
        m = self.first[index].lerp_(grad, .1)
        v = self.second[index].mul_(.999).addcmul_(grad, grad, value=.001)
        self.first[index], self.second[index] = m, v
        step = lr*(1-.999**t).sqrt()/(1-.9**t)
        data = self.data[index]-step*self.rates*m/(v.sqrt()+1e-10)
        anchor = self.prior[index, :3]
        data[:, :3] = anchor+(data[:, :3]-anchor).clamp(-.08, .08)
        data[:, 7:10].clamp_(-5.8, -1.25)
        self.data[index] = data

    @torch.no_grad()
    def split(self):
        keep = torch.where((self.data[:, 10].sigmoid() > .15) | (self.count < 5))[0]
        quality = self.importance[keep]/self.count[keep].clamp_min(1).sqrt()
        selected = keep[quality.topk(len(keep)//8).indices]
        selected = selected[self.importance[selected] > 0]
        normal = self.prior[selected, 3:]
        axis = normalize(torch.linalg.cross(normal, torch.randn_like(normal)))
        delta = .42*axis*self.data[selected, 7:8].exp()
        self.data[selected, :3] -= delta
        self.data[selected, 7:9] -= .25
        index = torch.cat((keep, selected))
        data = self.data[index]
        data[len(keep):, :3] += 2*delta
        order = self.ids[index].argsort(stable=True)
        return Cloud(data[order], self.prior[index[order]], self.ids[index[order]])

    def loss(self, index, data, table, k, view, target, depth, degree):
        prior = self.prior[index]
        # The dynamic subrange is usually small; a single vectorized transform preserves gradients.
        xyz, q = place(data[:, :3], data[:, 3:7], table[self.ids[index]])
        values, alpha, _ = rasterization(xyz, normalize(q), data[:, 7:10].exp(), data[:, 10].sigmoid(),
                                          data[:, 11:].reshape(len(data), -1, 3), view[None], k[None],
                                          target.shape[1], target.shape[0], near_plane=.4, far_plane=65, sh_degree=degree,
                                          render_mode='RGB+ED')
        rgb, z, a = values[0, :, :, :3], values[0, :, :, 3], alpha[0, :, :, 0]
        measured = (depth > 0).float()
        support = ((a.detach() > .15) | (depth > 0)).float()
        photo = ((rgb-target).abs().mean(2)*support).sum()/support.sum().clamp_min(1)
        geom = ((((z-depth).abs()/(depth+.1)).clamp_max(.5)+.25*(1-a))*measured).sum()
        delta = data[:, :3]-prior[:, :3]
        drift = delta.square().sum(1)+5*(delta*prior[:, 3:]).sum(1).square()
        return photo+.35*geom/measured.sum().clamp_min(1)+.4*drift.mean()+.002*data[:, 14:].square().mean()

    def save(self, path, cache, capture, poses, step):
        p = unpack(self.data.cpu())
        p.update(timestamps_ns=capture.info['timestamps_ns'], ids=self.ids.cpu(),
                 replay=torch.from_numpy(np.load(cache/'replay.npy')), holdout=capture.info['holdout'],
                 poses=poses.detach().cpu(), step=step)
        torch.save(p, path)


def train(args):
    cv2.setNumThreads(1)
    start = time.perf_counter()
    rng = np.random.default_rng(42)
    torch.manual_seed(42)
    args.out.mkdir(exist_ok=False, parents=True)
    capture = Capture(args.cache)
    cloud = Cloud(*seed(args.cache, args.budget, args.degree, rng))
    poses = torch.zeros((len(capture.views), 6), device='cuda', requires_grad=True)
    opt = torch.optim.Adam([poses], lr=.003, fused=True)
    print('initial static/total', cloud.offset, len(cloud.ids), flush=True)
    stats = []
    native = capture.images.shape[1:3][::-1]
    size = list(native) if args.full_resolution else [n//2 for n in native]
    crop_bounds = [n-n//2+1 for n in native]
    print('training raster', size, flush=True)
    for step in range(1, args.steps+1):
        epoch = (step-1) % len(poses)
        if epoch == 0:
            order = rng.permutation(len(poses))
        i = order[epoch]
        progress = step/args.steps
        crop = progress > .6 and step % 4 != 0
        if args.full_resolution and crop:
            # Keep epoch shuffles aligned with the mixed-resolution run.
            rng.integers(crop_bounds)
        scale = 1 if args.full_resolution or crop else 2
        k, image, depth = capture.sample(i, scale, rng, full=args.full_resolution)
        table = capture.objects[i]
        view = capture.views[i]
        index = visible(cloud.data, cloud.ids, table, view, k, cloud.offset, image.shape[1], image.shape[0])
        if len(index) < 12 and scale == 1 and not args.full_resolution:
            k, image, depth = capture.sample(i, 2, rng)
            index = visible(cloud.data, cloud.ids, table, view, k, cloud.offset, image.shape[1], image.shape[0])
        if len(index) < 12:
            raise ValueError(f"Insufficient seeded geometry for view {i}")
        data = cloud.data[index].requires_grad_()
        opt.zero_grad(set_to_none=True)
        camera = corrected(view, poses[i]) if args.pose and progress > .1 else view
        degree = 1 if progress < .2 else args.degree
        loss = cloud.loss(index, data, table, k, camera, image, depth, degree)
        if camera.requires_grad:
            loss = loss+.001*poses[i].square().mean()
        loss.backward()
        if camera.requires_grad:
            opt.step()
        cloud.update(index, data.grad, 1-.85*progress**2)
        if step in (args.steps//3, 2*args.steps//3):
            cloud = cloud.split()
        if step % 250 == 0 or step in (1, 10, args.steps):
            print(step, 'loss', float(loss.detach()), 'N', len(cloud.ids), 'sec',
                  round(time.perf_counter()-start, 2), flush=True)
        if step in (3000, 9000, args.steps):
            if not cloud.data.isfinite().all():
                raise ValueError('Non-finite Gaussian')
            cloud.save(args.out/f'step-{step}.pt', args.cache, capture, poses, step)
            stats.append({'steps': step, 'raster': size, 'full_resolution': args.full_resolution,
                          'seconds': time.perf_counter()-start,
                          'peak_mib': torch.cuda.max_memory_allocated()/2**20, 'static': cloud.offset,
                          'total': len(cloud.ids), 'pose_rms': float(poses.detach().tanh().square().mean().sqrt())})
            (args.out/'training.json').write_text(json.dumps(stats, indent=2))
    p = unpack(cloud.data[:cloud.offset].cpu())
    export_splats(p['xyz'], p['log_scale'], p['quat'], p['opacity'], p['dc'][:, None], p['sh'],
                  save_to=str(args.out/'scene.ply'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--steps', type=int, default=15000)
    parser.add_argument('--degree', type=int, choices=(1, 2, 3), default=2)
    parser.add_argument('--budget', type=int, default=500000)
    parser.add_argument('--full-resolution', action='store_true',
                        help='Train every step on the complete native 1600x900 frame')
    parser.add_argument('--pose', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.steps < 3 or args.budget < 12:
        parser.error('Invalid training budget')
    train(args)
