"""V9.5. Fit visible vehicle surfaces in their local frames, preserving the rest of RVGS v2."""
import argparse
import json
import time
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import torch
from gsplat import rasterization, spherical_harmonics
from torch.nn.functional import normalize

if __package__:
    from .quality import visible
    from .refine_actors import Recording, observations
    from .refine_static import gradient_loss
    from .scene import gpu, place
else:
    from quality import visible
    from refine_actors import Recording, observations
    from refine_static import gradient_loss
    from scene import gpu, place


class VehicleView(NamedTuple):
    frame: int
    actor: int
    image: np.ndarray
    k: np.ndarray
    view: np.ndarray
    objects: np.ndarray
    measured: np.ndarray
    context: np.ndarray


def crop(item, other):
    frame, actor, path, k, view, x, y, z, table, _ = item
    image = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_2)
    if image is None or image.shape[:2] != (450, 800):
        raise ValueError(path)
    margin = int(np.clip(max(np.ptp(x), np.ptp(y))*.3, 20, 96))
    left, top = max(0, x.min()-margin), max(0, y.min()-margin)
    right, bottom = min(800, x.max()+margin+1), min(450, y.max()+margin+1)
    photo = image[top:bottom, left:right, ::-1].copy()
    intrinsics = k.copy()
    intrinsics[:2, 2] -= (left, top)
    measured = np.zeros(photo.shape[:2], np.float32)
    measured[y-top, x-left] = z
    ox, oy, oz = other
    keep = (ox >= left) & (ox < right) & (oy >= top) & (oy < bottom)
    context = np.zeros_like(measured)
    context[oy[keep]-top, ox[keep]-left] = oz[keep]
    return VehicleView(frame, actor, photo, intrinsics, view, table, measured, context)


def masks(depth, context):
    hits = (depth > 0).astype('uint8')
    near = cv2.dilate(hits, np.ones((11, 11), np.uint8))
    # Exclude ambiguous labels next to hits, particularly at grazing body panels.
    outside = (context > 0) & (cv2.dilate(hits, np.ones((5, 5), np.uint8)) == 0)
    return near, outside


def render_vehicle(model, cloud, sample, training):
    h, w = sample.measured.shape
    k, view, objects = gpu(sample.k), gpu(sample.view), gpu(sample.objects)
    actor = sample.actor
    index = visible(cloud.data, cloud.ids, objects, view, k, cloud.offset, w, h)
    selected = cloud.ids[index] == actor
    rows = index[selected]
    if not len(rows):
        raise ValueError(f'No visible Gaussians for vehicle {actor}')
    vehicle = cloud.data[rows].requires_grad_(training)
    data = cloud.data[index]
    data[selected] = vehicle
    xyz, quat = place(data[:, :3], data[:, 3:7], objects[cloud.ids[index]])
    eye = -view[:3, :3].T @ view[:3, 3]
    rgb = spherical_harmonics(model.degree, xyz-eye, data[:, 11:].reshape(len(data), -1, 3))
    # A fourth channel accumulates only the selected instance's *visible* opacity.
    # All actors and the background share the same depth sort and transmittance.
    features = torch.cat(((rgb+.5).clamp_min(0), selected[:, None].float()), 1)
    values, _, _ = rasterization(xyz, normalize(quat), data[:, 7:10].exp(), data[:, 10].sigmoid(),
                                  features, view[None], k[None], w, h, near_plane=.4, far_plane=65,
                                  render_mode='RGB+ED')
    return rows, vehicle, values[0, :, :, :3], values[0, :, :, 3], values[0, :, :, 4]


def step(model, cloud, sample, rate):
    rows, vehicle, rgb, alpha, depth = render_vehicle(model, cloud, sample, True)
    image, measured, context = sample.image, sample.measured, sample.context
    near, outside = masks(measured, context)
    target = gpu(image)/255
    residual = rgb-target
    hits = gpu(measured)
    valid = (hits > 0).float()
    other = gpu(outside)
    # Supervise sparse glass and wheels where the car contributes to the image,
    # without learning the background in the corners of a projected bounding box.
    support = torch.maximum(gpu(near), (2*alpha.detach()).clamp_max(1))*(1-other)
    gray = target.mean(2)
    edge = (sum(d.abs() for d in torch.gradient(gray))/.1).clamp_max(1)
    weights = support*(1+1.5*edge)
    photo = (residual.abs().mean(2)*weights).sum()/weights.sum().clamp_min(1)
    photo += .4*gradient_loss(residual, support)
    n = valid.sum().clamp_min(1)
    color = (residual.square().mean(2)*valid).sum()/n
    geometry = (((depth-hits).abs()/(hits+1)).clamp_max(.5)*valid).sum()/n
    missing = ((1-alpha)*valid).sum()/n
    spill = (alpha*other).sum()/other.sum().clamp_min(1)
    drift = (vehicle[:, :3]-cloud.prior[rows, :3]).square().sum(1).mean()
    loss = photo+3*color+.45*geometry+.08*missing+.10*spill+drift
    grad, = torch.autograd.grad(loss, vehicle)
    active = grad.abs().amax(1) > 1.e-11
    cloud.update(rows[active], grad[active], rate)


@torch.no_grad()
def evaluate(model, cloud, test, preview):
    sums = np.zeros(8)
    for sample in test:
        _, _, rgb, alpha, z = render_vehicle(model, cloud, sample, False)
        image, measured, context = sample.image, sample.measured, sample.context
        if sample.actor in preview and sample is preview[sample.actor][0]:
            preview[sample.actor].append((rgb.clamp(0, 1)*255).round().byte().cpu().numpy())
        mask = measured > 0
        _, other = masks(measured, context)
        target = image.astype('f')/255
        error = np.square(rgb.cpu().numpy()-target).mean(2)
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        dx, dy = (cv2.Sobel(gray, cv2.CV_32F, x, 1-x, scale=1/8) for x in (0, 1))
        edge = mask & (cv2.magnitude(dx, dy) >= 12)
        opacity = alpha.cpu().numpy()
        sums += [mask.sum(), error[mask].sum(), abs(z.cpu().numpy()-measured)[mask].sum(),
                 edge.sum(), error[edge].sum(), opacity[mask].sum(), other.sum(), opacity[other].sum()]
    n, err, dz, edges, edge_err, alpha, outside, spill = sums
    return dict(points=int(n), psnr_db=-10*np.log10(max(err/n, 1.e-12)), depth_mae_m=dz/n,
                edges=int(edges), edge_psnr_db=-10*np.log10(max(edge_err/edges, 1.e-12)) if edges else None,
                hit_opacity=alpha/n, other_opacity=spill/outside if outside else None)


def select_views(test, count=4):
    # Choose by observed LiDAR support before evaluating either model.
    preview = {}
    for sample in sorted(test, key=lambda v: -np.count_nonzero(v.measured)):
        preview.setdefault(sample.actor, [sample])
        if len(preview) == count:
            break
    return preview


def write_preview(path, preview):
    crops = []
    for sample, before, after in preview.values():
        y, x = np.nonzero(sample.measured)
        roi = np.s_[max(0, y.min()-18):y.max()+19, max(0, x.min()-18):x.max()+19]
        crops.append((sample, [image[roi] for image in (sample.image, before, after)]))
    width = max(240, max(images[0].shape[1] for _, images in crops))
    strips = []
    for sample, images in crops:
        h, w = images[0].shape[:2]
        strip = np.full((h+32, width*3, 3), 25, np.uint8)
        labels = (f'Frame {sample.frame} / ID {sample.actor}', 'Input RVGS', 'V9.5')
        for j, (image, label) in enumerate(zip(images, labels)):
            x = j*width+(width-w)//2
            strip[32:, x:x+w] = image[:, :, ::-1]
            cv2.putText(strip, label, (x+5, 22), cv2.FONT_HERSHEY_SIMPLEX, .55,
                        (230, 230, 230), 1, cv2.LINE_AA)
        strips.append(strip)
    if not cv2.imwrite(str(path), np.vstack(strips)):
        raise OSError(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scene', 'model', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--holdout', type=int, default=10)
    args = parser.parse_args()
    if args.epochs < 1 or args.holdout < 2:
        parser.error('Invalid epochs or holdout interval')
    cv2.setNumThreads(1)
    start = time.perf_counter()
    model = Recording(args.model)
    if model.layers is None:
        parser.error('Requires a layered RVGS0002 model')
    model.check_holdout(args.holdout)
    train, test = observations(args.scene, model, args.holdout, layered=True, with_context=True)
    args.out.mkdir(parents=True, exist_ok=False)
    train = [crop(*v) for v in train]
    test = [crop(*v) for v in test]
    cloud = model.cloud()
    preview = select_views(test)
    report = dict(holdout=args.holdout, epochs=args.epochs, train_views=len(train), held_views=len(test),
                  vehicles=len({v.actor for v in train}), before=evaluate(model, cloud, test, preview))
    print(json.dumps(report), time.perf_counter()-start, flush=True)
    rng = np.random.default_rng(42)
    for e in range(args.epochs):
        for j, i in enumerate(rng.permutation(len(train))):
            progress = (e+j/len(train))/args.epochs
            step(model, cloud, train[i], .85*(1-.75*progress))
        print('epoch', e+1, time.perf_counter()-start, flush=True)
    if not np.all(model.layers[model.ids[(cloud.count > 0).cpu().numpy()]] == 1):
        raise ValueError('Non-vehicle rows were changed')
    path = args.out/'vehicles.rvgs'
    report['updated'] = model.save(path, cloud)
    report['seconds'] = round(time.perf_counter()-start, 2)
    report['peak_allocated_mib'] = round(torch.cuda.max_memory_allocated()/2**20)
    del cloud, model, train
    saved = Recording(path)
    report['after'] = evaluate(saved, saved.cloud(), test, preview)
    write_preview(args.out/'comparison.png', preview)
    (args.out/'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
