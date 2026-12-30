"""V9.3 native-resolution multi-view texture refinement for a frozen layered scene."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

if __package__:
    from .dataset import observations
    from .quality import unpack
    from .refine_actors import Recording
    from .refine_static import frustum, gradient_loss
    from .scene import export_ply, gpu, render
else:
    from dataset import observations
    from quality import unpack
    from refine_actors import Recording
    from refine_static import frustum, gradient_loss
    from scene import export_ply, gpu, render


def align(k, view, rgb, depth, alpha, image, mask):
    """Bounded camera-local direct alignment. Reserve alternate tiles for validation."""
    ref, target = (cv2.GaussianBlur(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), (5, 5), 1.)
                   for a in (rgb, image))
    dy, dx = np.gradient(target)
    valid = (mask > 0) & (alpha > .96) & (depth > 3) & (depth < 48)
    valid &= (cv2.dilate(depth, np.ones((3, 3), np.uint8))-
              cv2.erode(depth, np.ones((3, 3), np.uint8))) < .07*depth
    valid = cv2.erode(valid.astype('uint8'), np.ones((5, 5), np.uint8))
    valid[:3] = valid[-3:] = valid[:, :3] = valid[:, -3:] = 0
    y, x = np.nonzero(valid & (dx*dx+dy*dy > .012**2))
    check = (x//12+y//12) % 3 == 0
    if check.sum() < 100 or (~check).sum() < 200:
        return view, np.zeros(6)
    u, v = (x+.5-k[0, 2])/k[0, 0], (y+.5-k[1, 2])/k[1, 1]
    z = depth[y, x]
    ox, oy = dx[y, x]*k[0, 0], dy[y, x]*k[1, 1]
    xy = u*ox+v*oy
    jac = np.stack([ox/z, oy/z, -xy/z, -oy-v*xy, ox+u*xy, u*oy-v*ox], axis=1)
    residual = ref[y, x]-target[y, x]
    bound = np.array([.035]*3+[.003]*3)
    a = jac*bound
    weight = (~check)/(1+(residual/.06)**2)
    lhs = a.T*weight
    delta = np.linalg.solve(lhs @ a+np.eye(6)*(.001*weight.sum()), lhs @ residual)
    delta = bound*delta/max(1., np.abs(delta).max())
    rotation = cv2.Rodrigues(delta[3:])[0]
    points = np.stack([u*z, v*z, z], 1) @ rotation.T+delta[:3]
    proj = points @ k.T
    uv = proj[:, :2]/proj[:, 2:3]-.5
    sampled = cv2.remap(target, uv[check].astype('f')[:, None, :], None, cv2.INTER_LINEAR)[:, 0]
    error = np.abs(ref[y[check], x[check]]-sampled)
    if np.minimum(error, .08).mean() >= np.minimum(abs(residual[check]), .08).mean()*.997:
        return view, np.zeros(6)
    corrected = view.copy()
    corrected[:3] = rotation @ view[:3]
    corrected[:3, 3] += delta[:3]
    return corrected, delta


def visibility(alpha, depth, mask, measured):
    """Reject moving silhouettes, occlusion boundaries and inconsistent LiDAR depths."""
    z = depth[None, None]
    front = -F.max_pool2d(-z, 5, 1, 2)[0, 0]
    back = F.max_pool2d(z, 5, 1, 2)[0, 0]
    agree = (measured == 0) | ((depth-measured).abs() < .15+.04*measured)
    ok = ((mask > 0) & agree & (alpha > .88) & (depth > 1.2) & (depth < 60)
          & (back-front < .18+.065*depth))
    return 1-F.max_pool2d((~ok).float()[None, None], 5, 1, 2)[0, 0]


def refine(cloud, item, image, view, lr):
    k, _, _, mask, measured = item
    h, w = image.shape[:2]
    ratio = w/mask.shape[1]
    k = k.copy()
    k[:2] *= ratio
    idx = frustum(cloud.data[:cloud.offset, :3], gpu(k), gpu(view), w, h)
    if not len(idx):
        return
    packed = cloud.data[idx]
    colors = packed[:, 11:].detach().requires_grad_()
    model = unpack(torch.cat([packed[:, :11], colors], dim=1))
    rgb, z, alpha = render(model, k, view, w, h)
    target = gpu(image)/255.
    medium = F.avg_pool2d(target.permute(2, 0, 1)[None], 7, 1, 3, count_include_pad=False)
    high = target-medium[0].permute(1, 2, 0)
    hits = gpu(cv2.resize(measured, (w, h), interpolation=cv2.INTER_NEAREST))
    valid = visibility(alpha.detach(), z.detach(), gpu(cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)),
                       hits)
    # Fit only contributions visible in this exposure. Downweight residual occluders and outliers.
    diff = (rgb.detach()-target).abs().mean(2)
    valid *= (1-((diff-.15)/.25).clamp(0, 1))
    residual = rgb-(target+.12*high.clamp(-.10, .10)).clamp(0, 1)
    weights = valid*(1+2*(high.abs().mean(2)/.06).clamp_max(1))
    loss = (residual.abs().mean(2)*weights).sum()/weights.sum().clamp_min(1)
    supported = valid*(hits > 0)
    loss += .23*gradient_loss(residual, valid)
    loss += 4*((rgb-target).square().mean(2)*supported).sum()/supported.sum().clamp_min(1)
    grad, = torch.autograd.grad(loss, colors)
    # A hidden Gaussian must not drift through Adam momentum on an occluded view.
    active = grad.abs().amax(1) > 1.e-11
    selected = idx[active]
    # Only SH is trainable. Copy back the frozen parameters even if Cloud clamps scales.
    cloud.update(selected, F.pad(grad[active], (11, 0)), lr)
    cloud.data[selected, :11] = packed[active, :11]


def training_paths(scene, frames, stride):
    skip = {(c['name'], c['timestamp']) for f in frames[stride-1::stride] for c in f['cameras']}
    return [scene/c['image'] for f in frames for c in f['cameras'] if (c['name'], c['timestamp']) not in skip]


def save_colors(model, cloud, destination):
    n = cloud.offset
    fitted = cloud.data[:n, 11:].cpu().numpy().reshape(model.sh[:n].shape)
    if not np.isfinite(fitted).all():
        raise ValueError('Invalid texture coefficients')
    # Keep the source covariance, opacity, dynamic suffix, clock and pose table bit-exact.
    with model.path.open('rb') as src, destination.open('xb') as dst:
        dst.write(src.read(model.path.stat().st_size-model.sh.nbytes))
        fitted.astype('<f4', copy=False).tofile(dst)
        model.sh[n:].tofile(dst)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scene', 'model', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--holdout', type=int, default=10)
    parser.add_argument('--epochs', type=int, default=1)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    start = time.perf_counter()
    model = Recording(args.model)
    frames = json.loads((args.scene/'cameras.json').read_text())['frames']
    if not 2 <= args.holdout <= len(frames) or args.epochs < 1:
        parser.error('Invalid split or epochs')
    if [f['lidar_timestamp']*1000 for f in frames] != model.times.tolist():
        raise ValueError('Recording clock mismatch')
    model.check_holdout(args.holdout)
    paths = training_paths(args.scene, frames, args.holdout)
    args.out.mkdir(parents=True, exist_ok=False)
    samples, train, test = observations(args.scene, 4, len(frames), args.holdout,
                                        exclude_repeats=True, align_masks=True)
    if len(train) != len(paths):
        raise ValueError('Mismatched exposure paths')
    report = dict(holdout=args.holdout, train_views=len(paths), evaluation_views=len(test), epochs=args.epochs)
    del samples, test
    cloud = model.cloud()
    if not cloud.offset:
        raise ValueError('Expected a static layer')
    frozen = unpack(cloud.data[:cloud.offset])
    cameras, deltas = [], []
    for k, view, photo, mask, _ in train:
        rgb, z, alpha = render(frozen, k, view, 400, 225)
        corrected, delta = align(k, view, rgb.cpu().numpy(), z.cpu().numpy(), alpha.cpu().numpy(),
                                 photo.astype('f')/255, mask)
        cameras.append(corrected)
        deltas.append(delta)
    delta = np.asarray(deltas)
    report.update(static=cloud.offset, aligned=int(np.count_nonzero(delta.any(1))),
                  max_translation_mm=float(abs(delta[:, :3]).max()*1000),
                  max_rotation_mrad=float(abs(delta[:, 3:]).max()*1000))
    print(report, time.perf_counter()-start, flush=True)
    np.save(args.out/'corrections.npy', delta)
    # Limit view-dependent compensation of residual registration errors.
    cloud.rates[14:] *= .45
    rng = np.random.default_rng(42)
    for e in range(args.epochs):
        for j, i in enumerate(rng.permutation(len(paths))):
            image = cv2.imread(str(paths[i]))
            if image is None or image.shape != (900, 1600, 3):
                raise ValueError(paths[i])
            progress = (e+j/len(paths))/args.epochs
            refine(cloud, train[i], cv2.cvtColor(image, cv2.COLOR_BGR2RGB), cameras[i], .46*(1-.75*progress))
            if j % 200 == 0:
                print('epoch', e+1, 'view', j, 'seconds', time.perf_counter()-start, flush=True)
    save_colors(model, cloud, args.out/'texture.rvgs')
    export_ply(unpack(cloud.data[:cloud.offset]), args.out/'scene.ply')
    report.update(updated=int((cloud.count > 0).sum()), seconds=round(time.perf_counter()-start, 2),
                  peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20))
    (args.out/'metrics.json').write_text(json.dumps(report, indent=2)+'\n')
    print(report)


if __name__ == '__main__':
    main()
