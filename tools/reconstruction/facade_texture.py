"""Identify measured vertical planes and fuse visibility-checked camera detail on each facade."""
import struct

import cv2
import numpy as np
import torch
import torch.nn.functional as F

if __package__:
    from .ground_texture import register
    from .scene import gpu
else:
    from ground_texture import register
    from scene import gpu


MAX_PLANES, MAX_PIXELS = 24, 12_000_000
TEXEL = .025


def candidates(points, distance, relative_height):
    """Voxel thinning balances repeated passes and bounds plane fitting cost."""
    keep = (distance > 6) & (distance < 33) & (relative_height > -.6) & (relative_height < 8)
    xyz = np.ascontiguousarray(points[keep, :3])
    if not len(xyz):
        return xyz
    cells = np.floor(xyz/.11).astype(np.int32)
    _, unique = np.unique(cells.view('V12').ravel(), return_index=True)
    return xyz[unique]


def planes(xyz, route):
    """Fit dominant lines in plan view, then refine 3D slopes with bounded residuals."""
    rng = np.random.default_rng(249)
    for _ in range(18):
        if len(xyz) < 800:
            return
        sample = xyz[rng.choice(len(xyz), min(len(xyz), 5200), replace=False)]
        p, q = xyz[rng.integers(len(xyz), size=(2, 320))]
        vec = p[:, :2]-q[:, :2]
        scale = np.linalg.norm(vec, axis=1)
        normal = vec[:, ::-1]*[1., -1.]/scale[:, None].clip(.1)
        offset = (p[:, :2]*normal).sum(1)
        score = (np.abs(sample[:, :2] @ normal.T-offset) < .14).sum(0)*(scale > 4)
        if not score.any():
            return
        j = np.argmax(score)
        mask = abs(xyz[:, :2] @ normal[j]-offset[j]) < .2
        for radius in (.15, .11, .09):
            src = xyz[mask].astype('f8')
            if len(src) < 480:
                return
            center = src.mean(0)
            delta = src-center
            n = np.linalg.eigh(delta.T @ delta)[1][:, 0]
            mask = abs((xyz-center) @ n) < radius
        src = xyz[mask]
        # Eliminate the entire support including recessed frames before the
        # next fit, so a second parallel plane cannot compete for a window.
        xyz = xyz[abs((xyz-center) @ n) > .35]
        if abs(n[2]) > .14 or not len(src):
            continue
        u = np.cross([0, 0, 1], n)
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        xy = src @ np.stack((u, v), axis=1)
        order = np.argsort(xy[:, 0])
        breaks = np.flatnonzero(np.diff(xy[order, 0]) > 1.6)+1
        for rows in np.split(order, breaks):
            if len(rows) < 480:
                continue
            lo, hi = np.percentile(xy[rows], [.3, 99.7], axis=0)
            size = hi-lo
            if size[0] < 5.5 or size[1] < 2.4 or len(rows) < 5*np.prod(size):
                continue
            origin = (center @ n)*n+lo[0]*u+(lo[1]-1.8)*v
            size += [0, 4.8]
            mid = origin+.5*size[0]*u+.5*size[1]*v
            eye = route[np.linalg.norm((route-mid)[:, :2], axis=1).argmin()]
            front = n if n @ (eye-mid) > 0 else -n
            yield origin, front, u, v, size


def allocate(xyz, route):
    result, total = [], 0
    for origin, normal, u, v, size in planes(xyz, route):
        # Split long strips to bound projection and visibility buffers.
        for start in np.arange(0, size[0], 32.):
            width = int(round(min(32., size[0]-start)/TEXEL))
            height = int(round(size[1]/TEXEL))
            if width < 2 or height < 2 or total+width*height > MAX_PIXELS:
                continue
            result.append((origin+start*u, normal, u, v, width, height))
            total += width*height
            if len(result) == MAX_PLANES:
                break
        if len(result) == MAX_PLANES:
            break
    return result


def calibration(surfaces, cameras, names, pixels, road):
    probes = []
    for origin, _, u, v, width, height in surfaces:
        y, x = np.mgrid[:height:9, :width:9]
        probes.append(origin+TEXEL*(x.reshape(-1, 1)*u+y.reshape(-1, 1)*v))
    points = np.vstack(probes).astype('f')
    aligned = []
    for (k, view), name in zip(cameras, names):
        v = view.copy()
        if name in road:
            v[:3] = cv2.Rodrigues(np.asarray(road[name]))[0] @ v[:3]
        aligned.append((k, v))
    # Higher features retain a small per-exposure error. Fit residual rotations
    # separately while maintaining a single projection across all walls.
    proj, gains, info = register(points, aligned, np.arange(len(cameras)), pixels, 44)
    info.pop('rotation_rad', None)
    return proj, gains, info


@torch.no_grad()
def texture(surface, cameras, projection, gains, pixels):
    origin, normal, u, v, width, height = surface
    corners = np.stack([origin+TEXEL*(i*u+j*v) for i in (0, width) for j in (0, height)])
    y, x = torch.meshgrid(torch.arange(height, device='cuda'), torch.arange(width, device='cuda'), indexing='ij')
    xyz = gpu(origin)+TEXEL*(x[..., None]*gpu(u)+y[..., None]*gpu(v))
    total = xyz.new_zeros((height, width, 4))
    best = xyz.new_zeros((height, width))
    h, w = pixels.shape[1:]
    for i, (k, view) in enumerate(cameras):
        eye = -view[:3, :3].T @ view[:3, 3]
        distance = float((eye-origin) @ normal)
        q = corners @ projection[i, :, :3].T+projection[i, :, 3]
        if (distance < 2 or (q[:, 2] < 1).all() or (q[:, 2] > 48).all() or
                (q[:, :2] < 0).all(0).any() or (q[:, :2] > q[:, 2:]*[w, h]).all(0).any()):
            continue
        p = gpu(projection[i])
        proj = xyz @ p[:, :3].T+p[:, 3]
        d = proj[..., 2]
        grid = proj[..., :2]/d.clamp_min(1)[..., None]/gpu([w*.5, h*.5])-1
        tex = pixels[i]
        rgba = gpu(np.concatenate((tex['bgr'], tex['confidence'][..., None]), axis=2))
        sample = F.grid_sample(rgba.permute(2, 0, 1)[None], grid[None], align_corners=False)[0].permute(1, 2, 0)
        depth = gpu(tex['depth_mm'].astype('f')*.001)
        visible = F.grid_sample(depth[None, None], grid[None], align_corners=False, mode='nearest')[0, 0]
        incidence = distance/(xyz-gpu(eye)).norm(dim=2).clamp_min(1)
        edge = (1-grid.abs().amax(2))/.22
        agreement = (1.6-(d-visible).abs()/(.39+.027*d.clamp_min(1))).clamp(0, 1)
        quality = ((d > 1) & (d < 54))*sample[..., 3]/255*edge.clamp(0, 1)*agreement
        quality *= incidence**.84*(float(k[0, 0])/d.clamp_min(1)/40).clamp(.35, 1.25)
        best = torch.maximum(best, quality)
        sample[..., :3] *= float(gains[i])
        sample[..., 3] = 1
        total += sample*(quality**6)[..., None]
    total[..., :3] /= total[..., 3:].clamp_min(1.e-10)
    total[..., 3] = (best-.085)*850
    return total.clamp_(0, 255).round_().byte().cpu().numpy()


def bake(xyz, route, cameras, names, pixels, road):
    surfaces = allocate(xyz, route)
    if not surfaces:
        return b'', [], dict(planes=0, texels=0)
    projection, gains, info = calibration(surfaces, cameras, names, pixels, road)
    headers, textures = [], []
    count = 0
    for surface in surfaces:
        origin, normal, u, v, width, height = surface
        tex = texture(surface, cameras, projection, gains, pixels)
        if np.count_nonzero(tex[..., 3] > 128) < width*height*.10:
            continue
        headers.append(struct.pack('<12f3I', *origin, *normal, *(u/TEXEL), *(v/TEXEL), width, height, count))
        textures.append(tex)
        count += width*height
    info.update(planes=len(headers), texels=count)
    return b''.join(headers), textures, info
