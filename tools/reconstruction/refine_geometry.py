"""V9.4. Refine an RVGS static layer using neighboring LiDAR scans and camera exposures."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

if __package__:
    from .dataset import observations, static_scan, transform
    from .quality import unpack
    from .refine_actors import Recording
    from .refine_static import frustum, gradient_loss
    from .scene import export_ply, gpu, render
else:
    from dataset import observations, static_scan, transform
    from quality import unpack
    from refine_actors import Recording
    from refine_static import frustum, gradient_loss
    from scene import export_ply, gpu, render


def groups(frames, stride):
    """Match observations() ordering, excluding repeated held exposures and entire held scans."""
    held = {(c['name'], c['timestamp']) for f in frames[stride-1::stride] for c in f['cameras']}
    return [(i, c['name'], c['timestamp']) for i, f in enumerate(frames) for c in f['cameras']
            if (c['name'], c['timestamp']) not in held]


def neighborhood(items, poses):
    """Bound the time gap and spatial baseline independently. Never count one scan twice."""
    lookup = {(frame, name): (idx, stamp) for idx, (frame, name, stamp) in enumerate(items)}
    if len(lookup) != len(items):
        raise ValueError('Duplicate camera in one scan')
    result = []
    for frame, name, stamp in items:
        scans, views = [], []
        for direction in (-1, 1):
            camera = None
            count = 0
            for offset in range(1, 6):
                j = frame+direction*offset
                if (j, name) not in lookup:
                    continue
                idx, t = lookup[j, name]
                if not 0 < direction*(t-stamp) < 550000:
                    continue
                baseline = np.linalg.norm(poses[j, :, 3]-poses[frame, :, 3])
                if baseline > 4.5:
                    continue
                scans.append(j)
                count += 1
                if camera is None and .35 < baseline < 2.5:
                    camera = idx
                if count == 3:
                    break
            if camera is not None:
                views.append(camera)
        result.append((scans, views))
    return result


def zbuffers(scans, projection, height, width):
    """Nearest static return per pixel per scan, in the reference exposure."""
    rows = []
    for xyz in scans:
        q = xyz @ projection[:, :3].T + projection[:, 3]
        z = q[:, 2]
        u, v = (q[:, :2]/z[:, None].clamp_min(.1)).floor().long().unbind(1)
        ok = (z > 1) & (z < 60) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        buf = z.new_full((height*width,), 64.)
        buf.scatter_reduce_(0, (v*width+u).clamp(0, len(buf)-1), torch.where(ok, z, 64.), 'amin')
        rows.append(buf.view(height, width))
    return torch.stack(rows)


def consensus(buffers, measured, mask):
    """Use exact pixel returns, requiring corroboration from a distinct scan within one pixel."""
    nearest = -F.max_pool2d(-buffers, 3, 1, 1)
    front = buffers.amin(0)
    tolerance = .12+.013*front
    support = ((nearest-front).abs() < tolerance).sum(0)
    stable = (front < 60) & (support >= 2) & (nearest.amin(0) >= front-tolerance)
    # A new return must not displace or contradict a measured surface.
    local = -F.max_pool2d(-torch.where(measured > 0, measured, 64.)[None], 3, 1, 1)[0]
    stable &= (local >= front-tolerance)
    target = torch.where(measured > 0, measured, torch.where(stable, front, 0.))
    return torch.where(mask > 0, target, 0.)


def warp_loss(depth, rays, source, transform, reference, valid):
    """Backpropagate neighboring-view photometric error through camera Z only."""
    h, w = depth.shape
    direction = rays @ transform[:, :3].T
    q = direction*depth[..., None]+transform[:, 3]
    uv = q[..., :2]/q[..., 2:].clamp_min(.1)
    grid = uv*uv.new_tensor([2/w, 2/h])-1
    gray, mask = F.grid_sample(source[None, :2], grid[None], align_corners=False)[0]
    residual = (gray-reference).abs()
    with torch.no_grad():
        # Missing depths use a far sentinel. Interpolation would hide a nearby occluder.
        front = F.grid_sample(source[None, 2:], grid[None], mode='nearest', align_corners=False)[0, 0]
        ok = valid & (mask > .999) & (q[..., 2] > 1) & (q[..., 2] < front+.18+.02*front)
        # Suppress disocclusions, appearance changes and large baseline outliers.
        weight = ok*(1-(residual/.15).square()).clamp_min(0).square()
    return (weight*residual).sum()/weight.sum().clamp_min(1)


def step(cloud, item, scans, neighbors, rays, rate):
    k, view, image, mask, measured = item
    h, w = measured.shape
    inverse = gpu(np.linalg.inv(view))
    k, view = gpu(k), gpu(view)
    idx = frustum(cloud.data[:cloud.offset, :3], k, view, w, h)
    if not len(idx):
        return 0
    mask, measured = gpu(mask), gpu(measured)
    target = measured
    if len(scans) >= 2:
        target = consensus(zbuffers(scans, k @ view[:3], h, w), measured, mask)
    data = cloud.data[idx].requires_grad_()
    rgb, z, alpha = render(unpack(data), k, view, w, h)
    photo = gpu(image)/255
    residual = rgb-photo
    observed = (measured > 0).float()
    support = mask*((alpha.detach() > .4) | (target > 0))
    gray = photo.mean(2)
    contrast = sum(d.abs() for d in torch.gradient(gray))
    edge = (contrast/.1).clamp_max(1)
    weights = support*(1+2*observed+3*edge)
    color = (residual.abs().mean(2)*weights).sum()/weights.sum().clamp_min(1)
    color += .5*gradient_loss(residual, support)
    # Protect colors at object boundaries while changing geometry and transmittance.
    samples = observed+.5*(target > 0)
    color += 5*(residual.square().mean(2)*samples).sum()/samples.sum().clamp_min(1)
    weight = (target > 0).float()+2*observed
    error = ((z-target).abs()/(target+1)).clamp_max(.5)
    geometry = ((error+.12*(1-alpha))*weight).sum()/weight.sum().clamp_min(1)
    warp = 0
    if neighbors:
        valid = (mask > 0) & (alpha.detach() > .92) & (z > 3) & (z < 50)
        for sk, sv, simage, smask, sz in neighbors:
            depth = gpu(sz)
            front = -F.max_pool2d(-torch.where(depth > 0, depth, 64.)[None], 3, 1, 1)[0]
            source = torch.stack((gpu(simage).mean(2)/255, gpu(smask), front))
            projection = gpu(sk) @ gpu(sv)[:3] @ inverse
            warp += warp_loss(z, rays, source, projection, gray, valid)/len(neighbors)
    anchor = (data[:, :3]-cloud.prior[idx, :3]).square().sum(1).mean()
    loss = color+1.6*geometry+.06*warp+anchor
    grad, = torch.autograd.grad(loss, data)
    active = grad.abs().amax(1) > 1.e-11
    cloud.update(idx[active], grad[active], rate)
    return (target > 0).sum()-observed.sum()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scene', 'model', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--holdout', type=int, default=10)
    parser.add_argument('--epochs', type=int, default=1)
    args = parser.parse_args()
    start = time.perf_counter()
    cv2.setNumThreads(1)
    model = Recording(args.model)
    frames = json.loads((args.scene/'cameras.json').read_text())['frames']
    if not 2 <= args.holdout <= len(frames) or args.epochs < 1:
        parser.error('Invalid split or epochs')
    if model.times.tolist() != [f['lidar_timestamp']*1000 for f in frames]:
        raise ValueError('Mismatched recording clock')
    model.check_holdout(args.holdout)
    args.out.mkdir(parents=True, exist_ok=False)
    samples, train, test = observations(args.scene, 2, len(frames), args.holdout,
                                        exclude_repeats=True, align_masks=True)
    info = dict(holdout=args.holdout, epochs=args.epochs, train_views=len(train), evaluation_views=len(test))
    del samples, test
    items = groups(frames, args.holdout)
    if len(items) != len(train):
        raise ValueError('Mismatched training exposures')
    poses = np.loadtxt(args.scene/'poses.csv', ndmin=2)[:, 1:].reshape(-1, 3, 4)
    boxes = json.loads((args.scene/'offline_boxes.json').read_text())
    links = neighborhood(items, poses)
    scans = {}
    for i in sorted({j for ids, _ in links for j in ids}):
        pts = np.fromfile(args.scene/f'pointcloud/{i:06d}.bin', '<f4').reshape(-1, 4)[:, :3]
        scans[i] = gpu(static_scan(transform(pts, poses[i]), boxes[i])[0])
    if not any(len(ids) >= 2 for ids, _ in links):
        raise ValueError('Not enough adjacent training scans')
    cloud = model.cloud()
    cloud.rates[11:14] *= .65
    cloud.rates[14:] *= .35
    info.update(static=cloud.offset, scans=len(scans), camera_pairs=sum(len(v) for _, v in links),
                measured=sum(int(np.count_nonzero(item[4])) for item in train))
    print(info, flush=True)
    h, w = train[0][4].shape
    y, x = torch.meshgrid(torch.arange(h, device='cuda'), torch.arange(w, device='cuda'), indexing='ij')
    pixels = torch.stack((x+.5, y+.5, torch.ones_like(x)), 2)
    rng = np.random.default_rng(42)
    for e in range(args.epochs):
        extra = 0
        for j, i in enumerate(rng.permutation(len(train))):
            ids, views = links[i]
            rays = pixels @ gpu(np.linalg.inv(train[i][0])).T
            progress = (e+j/len(train))/args.epochs
            extra += step(cloud, train[i], [scans[t] for t in ids], [train[v] for v in views], rays,
                          .85*(1-.75*progress))
            if j % 200 == 0:
                print('epoch', e+1, 'view', j, 'seconds', time.perf_counter()-start, flush=True)
        info['extra_depth_pixels'] = int(extra)
        if not info['extra_depth_pixels']:
            raise ValueError('No independent depth support outside the original scan')
    info['updated'] = model.save(args.out/'geometry.rvgs', cloud, static=True)
    export_ply(unpack(cloud.data[:cloud.offset]), args.out/'scene.ply')
    info.update(seconds=round(time.perf_counter()-start, 2),
                peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20))
    (args.out/'metrics.json').write_text(json.dumps(info, indent=2)+'\n')
    print(info)


if __name__ == '__main__':
    main()
