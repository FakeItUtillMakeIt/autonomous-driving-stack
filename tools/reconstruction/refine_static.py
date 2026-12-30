"""V8.0 offline RVGS background refinement with measured planes and RGB gradients."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

if __package__:
    from .compare_quality import paired
    from .dataset import observations
    from .quality import unpack
    from .refine_actors import Recording
    from .scene import gpu, render
else:
    from compare_quality import paired
    from dataset import observations
    from quality import unpack
    from refine_actors import Recording
    from scene import gpu, render


def plane_anchors(xyz, samples):
    """Fit local LiDAR planes. Reject sparse, linear and multi-surface neighborhoods."""
    # Deduplicate repeated returns before PCA so one scan line cannot dominate.
    cells = np.floor(samples[:, :3]*20).astype(np.int64)
    if np.any(abs(cells) >= 32768):
        raise ValueError('Expected LiDAR samples in a local coordinate system')
    x, y, z = (cells+32768).T
    rows = np.unique((x << 32) | (y << 16) | z, return_index=True)[1]
    points = samples[rows, :3]
    if len(points) < 16:
        raise ValueError('Too few unique training returns')
    tree = cKDTree(points)
    planes = np.zeros((len(xyz), 4), np.float32)
    for start in range(0, len(xyz), 32768):
        part = slice(start, start+32768)
        distances, idx = tree.query(xyz[part], k=16, workers=4)
        patch = points[idx]
        center = patch.mean(1)
        d = patch-center[:, None]
        eig, vectors = np.linalg.eigh(d.transpose(0, 2, 1) @ d/16)
        normal = vectors[:, :, 0]
        gap = ((center-xyz[part])*normal).sum(1)
        good = ((distances[:, 0] < .18) & (distances[:, -1] < .55) &
                (eig[:, 0] < .08*eig[:, 1]) & (eig[:, 1] > .08*eig[:, 2]) &
                (eig[:, 0] < .025**2) & (np.abs(gap) < .10))
        planes[part, :3] = normal*good[:, None]
        planes[part, 3] = gap*good
    return planes


@torch.no_grad()
def frustum(xyz, k, view, width, height):
    projection = k @ view[:3]
    u, v, z = (xyz @ projection[:, :3].T+projection[:, 3]).unbind(1)
    margin = k[0, 0]*.8
    return torch.where((z > .4) & (z < 65) & (u > -margin) & (v > -margin) &
                       (u < width*z+margin) & (v < height*z+margin))[0]


def gradient_loss(residual, valid):
    # Both endpoints must be static. Do not teach box silhouettes as edges.
    total = 0
    for dim in (0, 1):
        pairs = valid.narrow(dim, 0, valid.shape[dim]-1) * valid.narrow(dim, 1, valid.shape[dim]-1)
        delta = torch.diff(residual, dim=dim)
        total = total+(delta.abs().mean(2)*pairs).sum()/pairs.sum().clamp_min(1)
    return total*.5


def step(cloud, planes, item, rate):
    k, view, image, mask, depth = item
    h, w = depth.shape
    k, view = gpu(k), gpu(view)
    idx = frustum(cloud.data[:cloud.offset, :3], k, view, w, h)
    if not len(idx):
        return
    data = cloud.data[idx].requires_grad_()
    rgb, z, alpha = render(unpack(data), k, view, w, h)
    target = gpu(image)/255
    depth = gpu(depth)
    measured = (depth > 0).float()
    support = gpu(mask)*((alpha.detach() > .35) | (depth > 0)).float()
    residual = rgb-target
    # Give extra weight to measured pixels and edges in the photograph.
    gray = target.mean(2)
    contrast = sum(d.abs() for d in torch.gradient(gray))
    weights = support*(1+2*measured+2*(contrast/.10).clamp_max(1))
    photo = (residual.abs().mean(2)*weights).sum()/weights.sum().clamp_min(1)
    geometry = (((z-depth).abs()/(depth+.1)).clamp_max(.4)+.18*(1-alpha))*measured
    delta = data[:, :3]-cloud.prior[idx, :3]
    plane = planes[idx]
    gap = (delta*plane[:, :3]).sum(1)-plane[:, 3]
    anchor = delta.square().sum(1)+3*gap.square()
    loss = (photo+.38*gradient_loss(residual, support)+.7*geometry.sum()/measured.sum().clamp_min(1)
            +.5*anchor.mean())
    grad, = torch.autograd.grad(loss, data)
    cloud.update(idx, grad, rate)


def static_model(cloud):
    model = unpack(cloud.data[:cloud.offset])
    model['ids'] = cloud.ids[:cloud.offset]
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', type=Path)
    parser.add_argument('model', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--holdout', type=int, default=10)
    args = parser.parse_args()
    if args.epochs < 1 or args.holdout < 2:
        parser.error('Expected at least one epoch and a holdout stride of at least two')
    cv2.setNumThreads(1)
    start = time.perf_counter()
    model = Recording(args.model)
    frames = json.loads((args.scene/'cameras.json').read_text())['frames']
    if [f['lidar_timestamp']*1000 for f in frames] != model.times.tolist():
        raise ValueError('RVGS timestamps and capture must match')
    if not (model.ids == 0).any():
        raise ValueError('No static Gaussians')
    args.out.mkdir(parents=True, exist_ok=False)
    samples, train, test = observations(args.scene, 2, len(frames), args.holdout, exclude_repeats=True)
    cloud = model.cloud()
    print('train/held views', len(train), len(test), 'static', cloud.offset, flush=True)
    anchors = plane_anchors(model.geom[:cloud.offset, :3], samples)
    del samples
    report = dict(train_views=len(train), held_views=len(test), holdout=args.holdout, epochs=args.epochs,
                  static=cloud.offset, planes=int(np.count_nonzero(anchors[:, :3].any(1))))
    planes = gpu(anchors)
    rng = np.random.default_rng(42)
    print(report, flush=True)
    for epoch in range(args.epochs):
        for j, index in enumerate(rng.permutation(len(train))):
            progress = (epoch+j/len(train))/args.epochs
            step(cloud, planes, train[index], .45*(1-.85*progress))
            if j % 200 == 0:
                print('epoch', epoch+1, 'step', j, 'elapsed', round(time.perf_counter()-start, 2), flush=True)
    dest = args.out/'static.rvgs'
    report['updated'] = model.save(dest, cloud, static=True)
    del cloud, train, model
    # Measure the files users will load, including RVGS covariance packing.
    models = [static_model(Recording(path).cloud()) for path in (args.model, dest)]
    report['paired'] = paired(models, test)
    report['seconds'] = round(time.perf_counter()-start, 2)
    report['peak_mib'] = round(torch.cuda.max_memory_allocated()/2**20)
    (args.out/'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(report)


if __name__ == '__main__':
    main()
