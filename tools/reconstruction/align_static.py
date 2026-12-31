"""Refit the static layer of a layered RVGS in a LiDAR-aligned vertical datum."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

if __package__:
    from . import multiview
    from .dataset import corridor, observations, seed_cloud
    from .height_alignment import align
    from .quality import unpack
    from .refine_actors import Recording
    from .refine_geometry import groups
    from .refine_static import frustum, gradient_loss
    from .scene import export_ply, gpu, render
else:
    import multiview
    from dataset import corridor, observations, seed_cloud
    from height_alignment import align
    from quality import unpack
    from refine_actors import Recording
    from refine_geometry import groups
    from refine_static import frustum, gradient_loss
    from scene import export_ply, gpu, render


def measured_layer(model, samples, count, route, rng):
    """Reseed in the corrected map. Old centers mix several incompatible scan heights."""
    distance, above = corridor(samples, route)
    inside = (distance < 1.3) & (above > -1.24) & (above < .65)
    observed, normal, radius = seed_cloud(samples[~inside], count, rng)
    n = int(np.searchsorted(model.ids, 1))
    geom = np.zeros((len(observed), 10), np.float32)
    geom[:, :3] = observed[:, :3]
    # Flatten against the measured tangent plane while keeping a thin normal component.
    cov = (np.eye(3)-.97*normal[:, :, None]*normal[:, None, :])*radius[:, None, None]**2
    geom[:, 3:9] = cov[:, [0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]]
    geom[:, 9] = .7
    sh = np.zeros((len(observed), *model.sh.shape[1:]), np.float32)
    sh[:, 0] = (observed[:, 3:]-.5)/.28209479
    model.sh = np.concatenate((sh, model.sh[n:]))
    model.geom = np.concatenate((geom, model.geom[n:]))
    model.ids = np.concatenate((np.zeros(len(observed), dtype=model.ids.dtype), model.ids[n:]))
    return len(observed)


@torch.no_grad()
def upper_layer(model, train, keys, route, count):
    """Fill above the LiDAR footprint. Keep the full dynamic suffix at its original row IDs."""
    cloud = model.cloud()
    static = unpack(cloud.data[:cloud.offset])
    estimates = []
    for name in sorted({key[1] for key in keys}):
        items = []
        for (_, lens, _), (k, view, rgb, mask, _) in zip(keys, train):
            if lens == name:
                k = k.copy()
                k[:2] *= .5
                photo = cv2.resize(rgb, (400, 225), interpolation=cv2.INTER_AREA)
                items.append((k, view, photo, mask[::2, ::2].copy(), None))
        estimates.append(multiview.reconstruct(items, static, 3))
    rows = np.vstack(estimates)
    d, above = corridor(rows, route)
    # Spurious stereo matches at rooflines can put "sky" inside the driving corridor.
    # Only LiDAR can supply nearby suspended geometry such as signal arms.
    rows = rows[(d > 5.5) | (above > 9)]
    seeds = multiview.fuse(rows, model.geom[:cloud.offset, :3], count)
    multiview.add_layer(model, seeds)
    if len(seeds) < count:
        # Empty rows have no contribution. Padding preserves compatibility with
        # existing motion and vehicle atlases even on sparsely observed routes.
        n = count-len(seeds)
        model.geom = np.pad(model.geom, ((n, 0), (0, 0)))
        model.sh = np.pad(model.sh, ((n, 0), (0, 0), (0, 0)))
        model.ids = np.pad(model.ids, (n, 0))
    return len(seeds)


def fit(cloud, item, rate):
    k, view, image, mask, depth = item
    h, w = depth.shape
    k, view = gpu(k), gpu(view)
    idx = frustum(cloud.data[:cloud.offset, :3], k, view, w, h)
    if not len(idx):
        return
    data = cloud.data[idx].requires_grad_()
    rgb, z, alpha = render(unpack(data), k, view, w, h)
    target, measured = gpu(image)/255, gpu(depth)
    hits = (measured > 0).float()
    support = gpu(mask)*((alpha.detach() > .35) | (measured > 0))
    residual = rgb-target
    gradient = sum(d.abs() for d in torch.gradient(target.mean(2)))
    weight = support*(1+2*hits+2*(gradient/.08).clamp_max(1))
    color = (residual.abs().mean(2)*weight).sum()/weight.sum().clamp_min(1)
    color += .5*gradient_loss(residual, support)
    color += 4*(residual.square().mean(2)*hits).sum()/hits.sum().clamp_min(1)
    geom = (((z-measured).abs()/(measured+.5)).clamp_max(.5)+.1*(1-alpha))*hits
    delta = data[:, :3]-cloud.prior[idx, :3]
    anchor = delta.square().sum(1)+2*(delta*cloud.prior[idx, 3:]).sum(1).square()
    loss = color+.85*geom.sum()/hits.sum().clamp_min(1)+.6*anchor.mean()
    grad, = torch.autograd.grad(loss, data)
    active = grad.abs().amax(1) > 1.e-11
    cloud.update(idx[active], grad[active], rate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scene', 'model', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--holdout', type=int, default=10)
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--static-budget', type=int,
                        help='Reseed this many static rows. Regenerate row-indexed atlases if changed.')
    args = parser.parse_args()
    start = time.perf_counter()
    cv2.setNumThreads(1)
    model = Recording(args.model)
    frames = json.loads((args.scene/'cameras.json').read_text())['frames']
    poses = np.loadtxt(args.scene/'poses.csv', ndmin=2)
    n = int(np.searchsorted(model.ids, 1))
    dynamic = len(model.ids)-n
    if args.static_budget is not None:
        if not 48 <= args.static_budget <= 10_000_000-dynamic:
            parser.error('Static budget outside RVGS capacity')
        n = args.static_budget
    if model.layers is None or n < 48 or args.epochs < 1 or not 2 <= args.holdout <= len(frames):
        parser.error('Expected a layered scene, holdout >=2 and positive epochs')
    model.check_holdout(args.holdout)
    if (not np.array_equal(poses[:, 0], np.arange(len(frames))) or
            model.times.tolist() != [f['lidar_timestamp']*1000 for f in frames]):
        parser.error('Mismatched scene, pose sequence or clock')
    args.out.mkdir(parents=True, exist_ok=False)
    poses = poses[:, 1:].reshape(-1, 3, 4)
    offsets, info = align(args.scene, poses, frames, args.holdout)
    route = poses[:, :, 3].copy()
    route[:, 2] += offsets
    model.aligned = True
    model.poses[:, 0, 2] = -offsets
    samples, train, test = observations(args.scene, 2, len(frames), args.holdout, exclude_repeats=True,
                                        align_masks=True, height_offsets=offsets)
    keys = groups(frames, args.holdout)
    if len(train) != len(keys):
        raise ValueError('Training exposure order mismatch')
    info.update(holdout=args.holdout, train_views=len(train), evaluation_views=len(test),
                static=n, dynamic=dynamic, epochs=args.epochs)
    del test
    rng = np.random.default_rng(42)
    measured = measured_layer(model, samples, n*3//4, route, rng)
    del samples
    stereo = upper_layer(model, train, keys, route, n-measured)
    info.update(lidar=measured, stereo=stereo, padding=n-measured-stereo)
    print(info, flush=True)
    cloud = model.cloud()
    cloud.rates[:3] *= 1.2
    cloud.rates[3:7] *= 1.6
    cloud.rates[7:11] *= 1.8
    cloud.rates[11:14] *= 1.4
    d, above = corridor(model.geom[:n], route)
    high = torch.as_tensor(np.flatnonzero((d < 5.5) & (above > 1.85) & (above < 8.)), device='cuda')
    info['overhead'] = len(high)
    for e in range(args.epochs):
        for j, i in enumerate(rng.permutation(len(train))):
            if j % 80 == 0:
                cloud.data[high, 7:10] = cloud.data[high, 7:10].clamp_max(np.log(.06))
            progress = (e+j/len(train))/args.epochs
            fit(cloud, train[i], 1.15*(.13**progress))
        print('epoch', e+1, 'elapsed', round(time.perf_counter()-start, 2), flush=True)
    cloud.data[high, 7:10] = cloud.data[high, 7:10].clamp_max(np.log(.06))
    info['updated'] = model.save(args.out/'aligned.rvgs', cloud, static=True)
    export_ply(unpack(cloud.data[:n]), args.out/'scene.ply')
    np.save(args.out/'height_offsets.npy', offsets)
    info.update(seconds=round(time.perf_counter()-start, 2),
                peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20))
    (args.out/'metrics.json').write_text(json.dumps(info, indent=2, allow_nan=False)+'\n')
    print(info)


if __name__ == '__main__':
    main()
