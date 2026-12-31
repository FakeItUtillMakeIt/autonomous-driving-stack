"""Build a view-independent road texture on a measured height field, using training views only."""
import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

if __package__:
    from .scene import gpu
else:
    from scene import gpu


MAX_TEXELS = 32_000_000


def subdivisions(elevation):
    return min(10, math.isqrt(MAX_TEXELS//elevation.size))


def warp_probes(xyz, cameras, pixels, max_depth):
    """Matched observations with stable visibility, before photometric alignment."""
    probes = []
    for (k, view), image in zip(cameras, pixels):
        p = xyz @ view[:3, :3].T+view[:3, 3]
        q = p @ k.T
        z = q[:, 2]
        u, v = (q[:, :2]/z[:, None].clip(1)-.5).T
        h, w = image.shape
        ids = np.flatnonzero((z > 2) & (z < max_depth) & (u > 16) & (u < w-16) & (v > 16) & (v < h-16))
        tex = image[np.rint(v[ids]).astype(int), np.rint(u[ids]).astype(int)]
        keep = (tex['confidence'] > 168) & (np.abs(tex['depth_mm']*.001-z[ids]) < .15+.036*z[ids])
        ids = ids[keep]
        probes.append((p[ids], ids))
    # Index 0 is the padding sentinel. Do not let it vote for a shared colour.
    rows = max(len(idx) for _, idx in probes)
    points = np.zeros((len(probes), rows, 3), 'f')
    ids = np.zeros((len(probes), rows), 'i8')
    for i, (p, idx) in enumerate(probes):
        ids[i, :len(idx)] = idx+1
        points[i, :len(idx)] = p
    return points, ids, len(xyz)+1


@torch.enable_grad()
def register(xyz, cameras, names, pixels, max_depth):
    """Solve a small shared rotation per lens and relative exposure per keyframe.

    Alternate robust world-colour estimation and small-angle direct registration.
    Reserve every fifth grid cell for checking the update before baking it.
    """
    pts, indices, n = warp_probes(xyz, cameras, pixels, max_depth)
    labels, lens = np.unique(names, return_inverse=True)
    fallback = (np.stack([k @ view[:3] for k, view in cameras]), np.ones(len(cameras)))
    ids = torch.as_tensor(indices, device='cuda')
    points = gpu(pts)
    lens = torch.as_tensor(lens, device='cuda')
    k = gpu(np.stack([k for k, _ in cameras]))
    scale = gpu([pixels.shape[2]*.5, pixels.shape[1]*.5])

    def sums(x):
        return x.new_zeros(n).scatter_add_(0, ids.flatten(), x.flatten())

    shared = (ids != 0) & (sums((ids != 0).float())[ids] >= 2)
    check = shared & (ids % 5 == 0)
    train = shared & ~check
    info = dict(observations=int(train.sum()), validation=int(check.sum()), accepted=False)
    if info['observations'] < 1000 or info['validation'] < 200:
        return *fallback, info
    # Log brightness prevents the trivial all-dark solution. Regularize the
    # residual gain more strongly than the shared lens response.
    theta = points.new_zeros((len(labels), 3), requires_grad=True)
    gain = points.new_zeros(len(cameras), requires_grad=True)
    rig = points.new_zeros(len(labels), requires_grad=True)
    optimizer = torch.optim.Adam([dict(params=[theta], lr=.16), dict(params=[gain, rig], lr=.45)])
    gray = np.stack([cv2.cvtColor(t['bgr'], cv2.COLOR_BGR2GRAY) for t in pixels])

    def errors(photo, validation=False, initial=False):
        rot = theta[lens, None]*.002
        q = points if initial else points+torch.linalg.cross(rot.expand_as(points), points)
        uvz = q @ k.transpose(1, 2)
        grid = uvz[:, :, :2]/uvz[:, :, 2:].clamp_min(1)/scale-1
        c = F.grid_sample(photo, grid[:, :, None], align_corners=False)[:, 0, :, 0]
        color = (c+20).log()*100
        if not initial:
            color = color+gain[:, None]+rig[lens, None]
        weight = (check if validation else train)/(1+(points[:, :, 2]/8)**2)
        with torch.no_grad():
            mean = (sums(color*weight)/sums(weight).clamp_min(.01))[ids]
            if not validation:
                weight *= torch.rsqrt(1+((color-mean)/14)**2)
                mean = (sums(color*weight)/sums(weight).clamp_min(.01))[ids]
        return (((color-mean).square()+36).sqrt()*weight).sum()/weight.sum()

    for sigma in (5, 2.3, 1, .45):
        photo = gpu(np.stack([cv2.GaussianBlur(a.astype('f'), (0, 0), sigma) for a in gray]))[:, None]
        for _ in range(60):
            optimizer.zero_grad(set_to_none=True)
            prior = .003*(theta.square().mean()+gain.square().mean())+.0008*rig.square().mean()
            (errors(photo)+prior).backward()
            optimizer.step()
            with torch.no_grad():
                theta.clamp_(-7, 7)
                gain.clamp_(-16, 16)
                rig.clamp_(-18, 18)
        for group in optimizer.param_groups:
            group['lr'] *= .55
    with torch.no_grad():
        before, after = float(errors(photo, True, True)), float(errors(photo, True))
        info.update(before=before, after=after)
        if not after < before*.995:
            return *fallback, info
        theta = theta.cpu().numpy()*.002
        rot = Rotation.from_rotvec(theta).as_matrix()
        p = np.stack([a @ rot[j] @ v[:3] for j, (a, v) in zip(lens.cpu().numpy(), cameras)])
        gains = gain+rig[lens]
        gains = torch.exp((gains-gains.mean())*.01).clamp(.80, 1.24).cpu().numpy()
        info.update(accepted=True, rotation_rad=dict(zip(labels.tolist(), theta.tolist())),
                    gains=[float(gains.min()), float(gains.max())])
        return p, gains, info


@torch.no_grad()
def bake(ground, origin, step, cameras, names, pixels):
    """Orthorectify at up to 2 cm per texel. Unknown surface cells remain transparent."""
    y, x = np.where(np.isfinite(ground))
    stride = max(1, math.ceil(len(y)/180000))
    x, y = x[::stride], y[::stride]
    points = np.column_stack((origin[0]+x*step, origin[1]+y*step, ground[y, x])).astype('f')
    projection, gains, report = register(points, cameras, names, pixels, 13)
    sub = subdivisions(ground)
    height, width = (s*sub for s in ground.shape)
    elevation = F.interpolate(gpu(ground)[None, None], ((ground.shape[0]-1)*sub+1, (ground.shape[1]-1)*sub+1),
                              mode='bilinear', align_corners=True)[0, 0]
    total = elevation.new_zeros((height, width, 4))
    best = elevation.new_zeros((height, width))
    pixel = step/sub
    h, w = pixels.shape[1:]
    scale = gpu([w*.5, h*.5])
    for i, (k, view) in enumerate(cameras):
        eye = -view[:3, :3].T @ view[:3, 3]
        # A bounding rectangle around the ground frustum avoids allocating
        # an output grid per lens over the entire route.
        corners = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]])
        bounds = corners @ np.linalg.inv(projection[i, :, :3]).T
        xy = (np.vstack((np.zeros((1, 2)), bounds[:, :2]*16))+eye[:2]-origin)/pixel
        x0, y0 = np.maximum(np.floor(xy.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(xy.max(0)).astype(int), elevation.shape[::-1])
        if x0 >= x1 or y0 >= y1:
            continue
        patch = np.s_[y0:y1, x0:x1]
        z = elevation[patch]
        y, x = torch.meshgrid(torch.arange(y0, y1, device='cuda'), torch.arange(x0, x1, device='cuda'),
                              indexing='ij')
        xyz = torch.stack((x*pixel+float(origin[0]), y*pixel+float(origin[1]), z.nan_to_num()), dim=-1)
        p = gpu(projection[i])
        q = xyz @ p[:, :3].T+p[:, 3]
        d = q[..., 2]
        uv = q[..., :2]/d.clamp_min(1)[..., None]
        grid = (uv/scale-1)[None]
        # Sample colour and visibility jointly. Depth is never blended across an occlusion.
        tex = pixels[i]
        rgb = gpu(np.ascontiguousarray(tex['bgr']))
        confidence = gpu(tex['confidence'].copy())/255
        rgba = torch.cat((rgb, confidence[..., None]), dim=2)
        sample = F.grid_sample(rgba.permute(2, 0, 1)[None], grid, align_corners=False)[0].permute(1, 2, 0)
        depth = gpu(tex['depth_mm'].astype('f')*.001)
        visible = F.grid_sample(depth[None, None], grid, mode='nearest', align_corners=False)[0, 0]
        valid = (d > 1) & (d < 16) & z.isfinite()
        u, v = uv.unbind(2)
        lower = h*(.89 if names[i] == 'CAM_BACK' else 1.)
        edge = torch.minimum(torch.minimum(u, w-u), torch.minimum(v, lower-v))
        score = (edge/58).clamp(0, 1)*sample[..., 3]*valid
        score *= (1.8-(visible-d).abs()/(.25+.045*d.clamp_min(1))).clamp(0, 1)
        dist = (xyz-gpu(eye)).norm(dim=2)
        score *= (5*float(k[0, 0])/620/dist.clamp_min(1)).clamp_max(1.1)**1.5
        weight = score**5
        sample[..., :3] *= float(gains[i])
        sample[..., 3] = 1
        total[patch] += sample*weight[..., None]
        best[patch] = torch.maximum(best[patch], score)
    total[..., :3] /= total[..., 3:].clamp_min(1.e-9)
    total[..., 3] = (best-.08)*1275
    texture = total.clamp_(0, 255).round_().byte().cpu().numpy()
    report.update(texels=int(np.count_nonzero(texture[..., 3])), resolution_m=float(pixel))
    return texture, report
