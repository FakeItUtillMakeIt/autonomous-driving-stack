"""V9.2. Fill upper-scene gaps with calibrated multi-view stereo from the six-camera recording."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

if __package__:
    from .dataset import corridor, observations
    from .quality import unpack
    from .refine_actors import Recording
    from .scene import gpu, render, export_ply
    from .refine_static import frustum, gradient_loss
else:
    from dataset import corridor, observations
    from quality import unpack
    from refine_actors import Recording
    from scene import gpu, render, export_ply
    from refine_static import frustum, gradient_loss


def neighbors(eyes, i, distances=(1., 2.6)):
    """Choose baselines in metres, rather than assuming constant speed or regular exposures."""
    baseline = np.linalg.norm(eyes-eyes[i], axis=1)
    result = []
    for side in (-1, 1):
        indices = np.flatnonzero(((np.arange(len(eyes))-i)*side > 0) & (baseline > .45) & (baseline < 4.5))
        for target in distances:
            if len(indices):
                j = indices[np.argmin(abs(baseline[indices]-target))]
                if j not in result:
                    result.append(int(j))
    return result


def camera_rays(k, view, height, width):
    y, x = np.mgrid[:height, :width]
    pixels = np.stack([x+.5, y+.5, np.ones_like(x)], axis=2)
    return pixels @ np.linalg.inv(k).T @ view[:3, :3]


def select_depth(cost, inv):
    """Sub-plane quadratic interpolation, rejecting ambiguous minima and depth limits."""
    score, index = cost.min(0)
    mid = index.clamp(1, len(inv)-2)
    left = cost.gather(0, (mid-1)[None])[0]
    right = cost.gather(0, (mid+1)[None])[0]
    offset = (.5*(left-right)/(left+right-2*score).clamp_min(1.e-6)).clamp(-.5, .5)
    depth = (inv[mid]+offset*(inv[1]-inv[0])).reciprocal()
    planes = torch.arange(len(inv), device=inv.device)[:, None, None]
    second = cost.masked_fill((planes-index).abs() <= 3, torch.inf).amin(0)
    valid = (index == mid) & (score < .17) & (second > score*1.10+.008)
    return torch.where(valid, depth, 0.)


def features(image, mask):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype('f')/255
    mean = cv2.blur(gray, (7, 7))
    var = np.maximum(cv2.blur(gray*gray, (7, 7))-mean**2, 0)
    return np.stack((gray, (gray-mean)/np.sqrt(var+.025**2), mask), axis=0)


def sweep(reference, sources, inv, rays, eye):
    """Warp source features in inverse camera Z. Keep agreement from at least two views."""
    _, h, w = reference.shape
    costs = []
    for k, view, source in sources:
        # K[R|t](eye + rays * z) / z. Pixels are defined at half-integer centers.
        p = k @ view[:3]
        direction = rays @ p[:, :3].T
        shift = p[:, :3] @ eye+p[:, 3]
        uvz = direction[None]+inv[:, None, None, None]*shift
        grid = uvz[..., :2]/uvz[..., 2:].clamp_min(.01)
        grid[..., 0] = grid[..., 0]*(2/w)-1
        grid[..., 1] = grid[..., 1]*(2/source.shape[1])-1
        warped = F.grid_sample(source[None], grid.reshape(1, -1, w, 2), align_corners=False)
        gray, local, mask = warped.view(3, len(inv), h, w)
        cost = (gray-reference[0]).abs()+.12*(local-reference[1]).abs()
        cost.masked_fill_((mask < .99) | (uvz[..., 2] < .1), 1.)
        costs.append(F.avg_pool2d(cost[None], 5, 1, 2, count_include_pad=False)[0])
    total = sum(costs)
    if len(costs) >= 3:
        # Tolerate one occluded source.
        total -= torch.stack(costs).amax(0)
    depth = select_depth(total/max(2, len(costs)-1), inv)
    return depth.masked_fill(reference[2] == 0, 0.)


def consistent(projections, depths, xyz):
    """Check geometry against separately estimated depths from neighboring keyframes."""
    hits = np.zeros(len(xyz), np.int32)
    for p, depth in zip(projections, depths):
        q = xyz @ p[:, :3].T+p[:, 3]
        z = q[:, 2]
        u, v = np.floor(q[:, :2]/z[:, None].clip(.1)).astype(int).T
        ok = (z > 1) & (u >= 0) & (v >= 0) & (u < depth.shape[1]) & (v < depth.shape[0])
        index = np.flatnonzero(ok)
        observed = depth[v[index], u[index]]
        hits[index] += abs(observed-z[index]) < (.18+.024*z[index])
    return hits


@torch.no_grad()
def reconstruct(items, static, interval):
    keys = np.arange(0, len(items), interval)
    eyes = np.array([-v[:3, :3].T @ v[:3, 3] for _, v, *_ in items])
    projected = [(gpu(k), gpu(v), gpu(features(rgb, mask))) for k, v, rgb, mask, _ in items]
    height, width = 122, 400
    inv = torch.linspace(1/70, 1/6, 96, device='cuda')
    depths = {}
    for i in keys:
        refs = neighbors(eyes, i)
        if len(refs) < 2:
            continue
        k, view = items[i][:2]
        rays = camera_rays(k, view, height, width)
        depth = sweep(projected[i][2][:, :height], [projected[j] for j in refs],
                      inv, gpu(rays), gpu(eyes[i]))
        depths[i] = depth.cpu().numpy()
    output = []
    for i, depth in depths.items():
        k, view, photo, mask, _ = items[i]
        y, x = np.nonzero(depth)
        rays = camera_rays(k, view, height, width)[y, x]
        xyz = eyes[i]+rays*depth[y, x, None]
        # Restrict the new layer to elevated, non-ground surfaces beyond nearby traffic.
        valid = (xyz[:, 2] > eyes[i, 2]+1.5) & (xyz[:, 2] < eyes[i, 2]+40)
        y, x, xyz = y[valid], x[valid], xyz[valid]
        others = [j for j in depths if i != j and .55 < np.linalg.norm(eyes[i]-eyes[j]) < 6.]
        if not others or not len(x):
            continue
        count = consistent([items[j][0] @ items[j][1][:3] for j in others],
                           [depths[j] for j in others], xyz)
        _, _, alpha = render(static, k, view, width, height)
        good = (count > 0) & (alpha.cpu().numpy()[y, x] < .8)
        color = photo[y, x]/255.
        footprint = depth[y, x]/k[0, 0]
        output.append(np.column_stack((xyz, color, footprint, count))[good].astype('f'))
    return np.vstack(output) if output else np.empty((0, 8), 'f')


def fuse(rows, existing, budget, *, allow_empty=False):
    if len(rows) < 12:
        if allow_empty:
            return rows[:0]
        raise ValueError('Too few consistent depth estimates')
    # Thin redundant oblique observations before limiting the global budget.
    cells = np.floor(rows[:, :3]/.19).astype(np.int32)
    order = np.lexsort((rows[:, 6], -rows[:, 7]))
    chosen = order[np.unique(cells[order].view('V12').ravel(), return_index=True)[1]]
    rows = rows[chosen]
    xyz = rows[:, :3]
    distances = cKDTree(xyz).query(xyz, k=6, workers=4)[0]
    gap = cKDTree(existing).query(xyz, distance_upper_bound=.18, workers=4)[0]
    keep = (distances[:, -1] < .55) & (gap > .12)
    rows = rows[keep]
    if len(rows) > budget:
        # Deterministic weighted sampling avoids allocating everything to low-speed frames.
        weight = np.sqrt(np.minimum(rows[:, 7], 4))/(.08+rows[:, 6])
        score = np.log(np.random.default_rng(42).uniform(1.e-8, 1., len(rows)))/weight
        rows = rows[np.argpartition(score, -budget)[-budget:]]
    if len(rows) < 12:
        if allow_empty:
            return rows[:0]
        raise ValueError('No supported geometry outside the existing model')
    return rows


def extract(scene, model, out, stride, interval, budget, *, registration=None):
    frames = json.loads((scene/'cameras.json').read_text())['frames']
    if [f['lidar_timestamp']*1000 for f in frames] != model.times.tolist():
        raise ValueError('Mismatched recording')
    model.check_holdout(stride)
    offsets = -model.poses[:, 0, 2] if model.aligned else None
    _, train, test = observations(scene, 4, len(frames), stride, exclude_repeats=True, align_masks=True,
                                  height_offsets=offsets, registration=registration)
    # Group by camera name even when a repeated exposure is excluded from the split.
    held = {(c['name'], c['timestamp']) for f in frames[stride-1::stride] for c in f['cameras']}
    names = [c['name'] for f in frames for c in f['cameras'] if (c['name'], c['timestamp']) not in held]
    if len(names) != len(train):
        raise ValueError('Exposure grouping mismatch')
    cloud = model.cloud()
    static = unpack(cloud.data[:cloud.offset])
    estimates = []
    for name in sorted(set(names)):
        rows = reconstruct([item for key, item in zip(names, train) if key == name], static, interval)
        print(name, len(rows), flush=True)
        estimates.append(rows)
    rows = np.vstack(estimates)
    if model.aligned:
        # Additional stereo geometry needs two corroborating keyframes. Keep
        # ambiguous roofline matches out of the vehicle's swept corridor.
        route = np.loadtxt(scene/'poses.csv')[:, 1:].reshape(-1, 3, 4)[:, :, 3].copy()
        route[:, 2] += offsets
        distance, above = corridor(rows, route)
        rows = rows[(rows[:, 7] >= 2) & ((distance > 5.5) | (above > 9))]
    seeds = fuse(rows, model.geom[:cloud.offset, :3], budget, allow_empty=model.aligned)
    np.save(out/'stereo.npy', seeds)
    return train, seeds, dict(train_views=len(train), evaluation_views=len(test),
                              consistent=sum(map(len, estimates)), added=len(seeds))


def add_layer(model, seeds):
    n = int(np.searchsorted(model.ids, 1))
    xyz = seeds[:, :3]
    geom = np.zeros((len(xyz), 10), np.float32)
    geom[:, :3] = xyz
    sh = np.zeros((len(xyz), *model.sh.shape[1:]), np.float32)
    sh[:, 0] = (seeds[:, 3:6]-.5)/.28209479
    d, neighbors = cKDTree(xyz).query(xyz, k=12, workers=4)
    patches = xyz[neighbors]
    centered = patches-patches.mean(1, keepdims=True)
    eig, axes = np.linalg.eigh(centered.transpose(0, 2, 1) @ centered)
    planar = eig[:, 0] < .2*eig[:, 1]
    radius = np.clip(d[:, 3]*.67, .065, .27)
    scale = radius[:, None]*np.column_stack((np.where(planar, .16, .58),
                                            np.full(len(xyz), .92), np.ones(len(xyz))))
    basis = axes*scale[:, None, :]
    cov = basis @ basis.transpose(0, 2, 1)
    geom[:, 3:9] = cov[:, [0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]]
    geom[:, 9] = np.clip(.42+.08*seeds[:, 7], .5, .8)
    model.ids = np.concatenate((np.zeros(n+len(xyz), '<u4'), model.ids[n:]))
    model.geom = np.concatenate((model.geom[:n], geom, model.geom[n:]))
    model.sh = np.concatenate((model.sh[:n], sh, model.sh[n:]))
    return n


def refine(cloud, start, item, rate):
    k, view, image, mask, depth = item
    k, view = gpu(k), gpu(view)
    h, w = 122, image.shape[1]
    # Include nearby surfaces in the depth ordering but update only the stereo rows.
    idx = frustum(cloud.data[:cloud.offset, :3], k, view, w, h)
    extra = idx[idx >= start]
    if not len(extra):
        return
    data = cloud.data[extra].requires_grad_()
    packed = torch.cat((cloud.data[idx[idx < start]], data))
    rgb, z, alpha = render(unpack(packed), k, view, w, h)
    residual = rgb-gpu(image[:h])/255
    valid = gpu(mask[:h])*(alpha.detach() > .15)
    photo = (valid*residual.abs().mean(2)).sum()/valid.sum().clamp_min(1)
    measured = gpu(depth[:h])
    error = ((z-measured).abs()/(measured+.1)).clamp_max(.5)
    anchor = (data[:, :3]-cloud.prior[extra, :3]).square().sum(1).mean()
    loss = (photo+.3*gradient_loss(residual, valid)+anchor+
            .5*(error*(measured > 0)).sum()/(measured > 0).sum().clamp_min(1))
    grad, = torch.autograd.grad(loss, data)
    cloud.update(extra, grad, rate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scene', 'model', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--holdout', type=int, default=10)
    parser.add_argument('--interval', type=int, default=3)
    parser.add_argument('--budget', type=int, default=210000)
    parser.add_argument('--epochs', type=int, default=2)
    args = parser.parse_args()
    if args.holdout < 2 or args.interval < 1 or args.budget < 12 or args.epochs < 1:
        parser.error('Check evaluation split, keyframe interval or seed budget')
    cv2.setNumThreads(1)
    start = time.perf_counter()
    model = Recording(args.model)
    args.out.mkdir(parents=True, exist_ok=False)
    train, seeds, info = extract(args.scene, model, args.out, args.holdout, args.interval, args.budget)
    base = add_layer(model, seeds)
    info.update(original_static=base, holdout=args.holdout, interval=args.interval, epochs=args.epochs,
                stereo_seconds=round(time.perf_counter()-start, 2))
    print(info, flush=True)
    cloud = model.cloud()
    rng = np.random.default_rng(42)
    for e in range(args.epochs):
        for j, i in enumerate(rng.permutation(len(train))):
            progress = (e+j/len(train))/args.epochs
            refine(cloud, base, train[i], 1.15*(1-.8*progress))
        print('epoch', e+1, time.perf_counter()-start, flush=True)
    info['updated'] = model.save(args.out/'multiview.rvgs', cloud, static=True)
    export_ply(unpack(cloud.data[:cloud.offset]), args.out/'scene.ply')
    info.update(static=cloud.offset, seconds=round(time.perf_counter()-start, 2),
                peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20))
    (args.out/'metrics.json').write_text(json.dumps(info, indent=2)+'\n')
    print(info)


if __name__ == '__main__':
    main()
