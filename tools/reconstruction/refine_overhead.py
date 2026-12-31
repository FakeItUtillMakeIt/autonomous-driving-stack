"""Refit sparse static objects over the road against local backgrounds."""
import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

if __package__:
    from .align_static import corridor
    from .quality import unpack
    from .refine_static import gradient_loss
    from .scene import gpu, render
else:
    from align_static import corridor
    from quality import unpack
    from refine_static import gradient_loss
    from scene import gpu, render


def support(xyz, k, view, mask):
    p = k @ view[:3]
    q = xyz @ p[:, :3].T+p[:, 3]
    z = q[:, 2]
    uv = q[:, :2]/z[:, None].clip(1)
    h, w = mask.shape
    ids = np.flatnonzero((z > 3) & (z < 60) & (uv > 0).all(1) & (uv < [w*2, h*2]).all(1))
    u, v = (uv[ids]/2).astype(int).T
    ids = ids[mask[v, u] > 0]
    if len(ids) < 14 or (len(ids) < 100 and np.median(z[ids]) > 38):
        return None
    radius = np.clip(np.rint(k[0, 0]*.23/z[ids]), 4, 36).astype(int)
    return ids, uv[ids].astype(int), radius


def observations(scene, frames, train, keys, rotation, xyz):
    """Hold a bounded set of native-resolution neighbourhoods, excluding actor silhouettes."""
    pixels = 0
    for (i, name, _), (k, view, _, mask, _) in zip(keys, train):
        view, k = view.copy(), k.copy()
        k[:2] *= 2
        if name in rotation:
            view[:3] = cv2.Rodrigues(np.array(rotation[name]))[0] @ view[:3]
        subset = support(xyz, k, view, mask)
        if subset is None:
            continue
        ids, uv, radius = subset
        pad = 2*radius.max()+12
        x, y = np.maximum(uv.min(0)-pad, 0)
        right, bottom = np.minimum(uv.max(0)+pad+1, [1600, 900])
        if pixels+(right-x)*(bottom-y) > 24_000_000:
            break
        path = scene/next(c['image'] for c in frames[i]['cameras'] if c['name'] == name)
        image = cv2.imread(str(path))
        if image is None or image.shape[:2] != (900, 1600):
            raise ValueError(path)
        image = image[y:bottom, x:right, ::-1].astype('f')/255
        valid = cv2.resize(mask, (1600, 900), interpolation=cv2.INTER_NEAREST)[y:bottom, x:right]
        region = np.zeros(valid.shape, np.float32)
        for pt, r in zip(uv, radius):
            cv2.circle(region, tuple(pt-[x, y]), int(r), 1, -1)
        # Estimate the colour behind the thin object using only nearby
        # background samples. Ignore patches with no such support.
        sigma = max(3, int(np.median(radius)))
        outside = (1-region)*valid
        coverage = cv2.GaussianBlur(outside, (0, 0), sigma)
        background = cv2.GaussianBlur(image*outside[..., None], (0, 0), sigma)/coverage.clip(1.e-5)[..., None]
        weight = valid*np.minimum(1, coverage/.001)*cv2.GaussianBlur(region, (0, 0), .5*sigma)
        if weight.sum() < 64:
            continue
        pixels += valid.size
        k[:2, 2] -= [x, y]
        yield ids, (gpu(k), gpu(view), gpu(image), gpu(weight), gpu(background))


def seed(xyz, data, spare):
    """Split along the measured principal tangent, reusing only low-opacity static rows."""
    distance, ids = cKDTree(xyz).query(xyz, k=6)
    local = xyz[ids]-xyz[:, None]
    _, axes = np.linalg.eigh(local.transpose(0, 2, 1) @ local)
    axes[:, :, 0] *= np.sign(np.linalg.det(axes))[:, None]
    data[:, 3:7] = gpu(Rotation.from_matrix(axes).as_quat()[:, [3, 0, 1, 2]])
    data[:, 7:10] = gpu(np.log([.04, .055, .08]))
    data[:, 9] = gpu(np.log(distance[:, 3].clip(.08, .18)*.8))
    data[:, 10] = 1.4
    data[:, 11:14] = (.27-.5)/.28209479
    data[:, 14:] = 0
    extra = data[:spare].repeat(2, 1)
    extra[:spare, :3] += gpu(.04*axes[:spare, :, 2])
    extra[spare:, :3] -= gpu(.04*axes[:spare, :, 2])
    extra[:, 7:10] -= .45
    return torch.cat((data, extra), dim=0)


def residuals(packed, patch):
    k, view, image, weight, background = patch
    rgb, _, alpha = render(unpack(packed), k, view, image.shape[1], image.shape[0])
    residual = rgb+(1-alpha[..., None])*background-image
    return residual, alpha, weight


@torch.no_grad()
def error(data, patches):
    losses = []
    for patch in patches:
        delta, _, weight = residuals(data, patch)
        losses.append((delta.square().mean(2)*weight).sum()/weight.sum())
    return float(torch.stack(losses).mean())


@torch.enable_grad()
def optimize(initial, patches):
    params = initial.clone().requires_grad_()
    optimizer = torch.optim.Adam([params], lr=.015)
    rate = gpu([.19]*3+[.9]*4+[1.]*3+[2.1]+[1.2]*3+[.15]*(initial.shape[1]-14))
    rng = np.random.default_rng(777)
    for epoch in range(18):
        optimizer.param_groups[0]['lr'] = .015 if epoch < 9 else .006 if epoch < 15 else .002
        for j in rng.permutation(len(patches)):
            optimizer.zero_grad(set_to_none=True)
            delta = (params-initial)*rate
            data = initial+delta
            residual, alpha, weight = residuals(data, patches[j])
            err = residual.abs().mean(2)+2.5*residual.square().mean(2)
            loss = ((err+.018*alpha)*weight).sum()/weight.sum()+.25*gradient_loss(residual, weight)
            loss += .19*delta[:, :3].square().mean()+.008*data[:, 14:].square().mean()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                params[:, :3].clamp_(initial[:, :3]-.2/rate[:3], initial[:, :3]+.2/rate[:3])
                params[:, 7:10].clamp_(-5., -2.04)
    return initial+(params.detach()-initial)*rate


@torch.no_grad()
def refine(model, cloud, route, scene, frames, train, keys, rotation):
    geom = model.geom[:cloud.offset]
    distance, height = corridor(geom, route)
    rows = np.flatnonzero((distance < 5.5) & (height > 1.85) & (height < 8.) & (geom[:, 9] > .02))
    info = dict(candidates=len(rows), accepted=False)
    # Dense ceilings, canopies and flyovers require a different background model.
    if not 14 <= len(rows) <= 1800:
        return info
    counts = np.zeros(len(rows), int)
    patches = []
    for idx, patch in observations(scene, frames, train, keys, rotation, geom[rows, :3]):
        counts[idx] += 1
        patches.append(patch)
    rows = rows[counts >= 3]
    if len(patches) < 12 or len(rows) < 14:
        return info
    spare = np.flatnonzero(geom[:, 9] < .02)
    spare = spare[np.argsort(geom[spare, 9])[:len(rows)*2]]
    extra = len(spare)//2
    initial = seed(geom[rows, :3], cloud.data[rows], extra)
    train_patches = [p for i, p in enumerate(patches) if i % 8]
    validation = patches[::8]
    before = error(cloud.data[rows], validation)
    data = optimize(initial, train_patches)
    after = error(data, validation)
    info.update(sources=len(train_patches), validation=len(validation), refined=len(rows),
                reused=extra*2, before=before, after=after)
    if after < .98*before:
        ids = np.r_[rows, spare[:2*extra]]
        cloud.data[ids] = data
        cloud.count[ids] = 1
        info['accepted'] = True
    return info
