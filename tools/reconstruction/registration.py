"""Offline static map to camera registration for aligned RVGS recordings."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from scipy.sparse import block_diag, coo_matrix, eye
from scipy.sparse.linalg import spsolve

from .dataset import camera_matrices
from .exposure import camera_order
from .joint_views import views
from .layers import exposure_pose
from .quality import unpack, visible
from .refine_actors import Recording
from .scene import gpu, render


def follow(source, image, xy, guess, valid):
    """Pyramidal feature tracking checked in both directions, in OpenCV pixel coordinates."""
    opts = dict(winSize=(17, 17), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    q, status, error = cv2.calcOpticalFlowPyrLK(source, image, xy, guess.copy(), **opts)
    p, back, _ = cv2.calcOpticalFlowPyrLK(image, source, q, xy.copy(), **opts)
    h, w = valid.shape
    keep = ((status[:, 0] > 0) & (back[:, 0] > 0) & (error[:, 0] < 24)
            & (np.linalg.norm(p-xy, axis=1) < .75) & (np.linalg.norm(q-guess, axis=1) < 9)
            & (q > 9).all(1) & (q < [w-10, h-10]).all(1))
    i = np.flatnonzero(keep)
    u, v = np.rint(q[i]).astype(int).T
    i = i[valid[v, u]]
    return i, q[i]


def correspondences(item, synthetic, depth, alpha, view, previous):
    """Return static camera-space anchors and their observed subpixel image locations."""
    image = cv2.cvtColor(item.rgb, cv2.COLOR_RGB2GRAY)
    kernel = np.ones((5, 5), 'u1')
    valid = ((depth > 3) & (depth < 52) & (alpha > .88)
             & (cv2.dilate(depth, kernel)-cv2.erode(depth, kernel) < .25+.05*depth)
             & (cv2.dilate(item.layer, np.ones((25, 25), 'u1')) == 0))
    if item.camera == 'CAM_BACK':
        valid[int(.87*len(valid)):] = False
    gray = cv2.cvtColor(synthetic, cv2.COLOR_RGB2GRAY)
    points = cv2.goodFeaturesToTrack(gray, 500, .004, 11, mask=valid.astype('u1'), blockSize=5)
    direct = np.empty((0, 5))
    if points is not None:
        xy = points.reshape(-1, 2)
        i, loc = follow(gray, image, xy, xy, valid)
        u, v = np.rint(xy[i]).astype(int).T
        rays = np.column_stack((xy[i]+.5, np.ones(len(i)))) @ np.linalg.inv(item.k).T
        direct = np.column_stack((rays*depth[v, u, None], loc+.5))
    world = (direct[:, :3]-view[:3, 3]) @ view[:3, :3]
    state = item.stamp, image, world, np.ascontiguousarray(direct[:, 3:]-.5, dtype='f')
    shared = np.empty((0, 5))
    if previous is not None and 0 < item.stamp-previous[0] <= 300000:
        _, source, xyz, old = previous
        cam = xyz @ view[:3, :3].T+view[:3, 3]
        projected = cam @ item.k.T
        pixels = projected[:, :2]/projected[:, 2:].clip(1)-.5
        h, w = valid.shape
        rows = np.flatnonzero((cam[:, 2] > 3) & (pixels > 10).all(1) & (pixels < [w-11, h-11]).all(1))
        u, v = np.rint(pixels[rows]).astype(int).T
        rows = rows[valid[v, u] & (abs(depth[v, u]-cam[rows, 2]) < .15+.025*depth[v, u])]
        if len(rows):
            index, loc = follow(source, image, old[rows], pixels[rows].astype('f'), valid)
            shared = np.column_stack((cam[rows[index]], loc+.5))
    return direct, shared, state


@torch.no_grad()
def extract(scene, model, stride, held, names, cloud):
    previous = {}
    data = []
    for item in views(scene, model, stride, held=held):
        table = exposure_pose(model.times, model.poses, item.frame, item.stamp)
        # Static row zero translates the aligned map into the exposure's local datum.
        view = item.view.copy()
        view[:3, 3] += view[:3, :3] @ table[0, :3]
        h, w = item.depth.shape
        k, v = gpu(item.k), gpu(view)
        n = cloud.offset
        rows = visible(cloud.data[:n], cloud.ids[:n], gpu(table), v, k, n, w, h)
        if not len(rows):
            continue
        rgb, depth, alpha = render(unpack(cloud.data[rows]), k, v, w, h)
        image = (rgb*255).clamp(0, 255).round().byte().cpu().numpy()
        a, b, state = correspondences(item, image, depth.cpu().numpy(), alpha.cpu().numpy(),
                                      view, previous.get(item.camera))
        previous[item.camera] = state
        slot = 6*item.frame+names.index(item.camera)
        for group, obs in enumerate((a, b)):
            if len(obs):
                data.append(np.column_stack((np.full(len(obs), slot), np.full(len(obs), group), obs)))
    if not data:
        raise ValueError('No usable static correspondences')
    return np.vstack(data)


def clocks(frames, poses):
    """Camera-local motion per second, calculated on the actual exposure clock."""
    stamp = np.array([[c['timestamp'] for c in f['cameras']] for f in frames], 'i8')
    if len(frames) < 2 or np.any(np.diff(stamp, axis=0) <= 0):
        raise ValueError('Expected increasing exposure times for each camera')
    optics = [[camera_matrices(c, pose, .5) for c in f['cameras']] for f, pose in zip(frames, poses)]
    k = np.array([[a for a, _ in row] for row in optics])
    view = np.array([[v for _, v in row] for row in optics])
    delta = view[1:] @ np.linalg.inv(view[:-1])
    angle = Rotation.from_matrix(delta[..., :3, :3].reshape(-1, 3, 3)).as_rotvec().reshape(-1, 6, 3)
    dt = np.diff(stamp, axis=0)[..., None]*1.e-6
    velocity = np.concatenate((delta[..., :3, 3], angle), 2)/dt
    valid = (dt <= .3) & (dt >= .02)
    # Average only adjacent valid velocity estimates.
    def adjacent_sum(x):
        return np.concatenate((x[:1]*0, x))+np.concatenate((x, x[:1]*0))

    motion = adjacent_sum(velocity*valid)/adjacent_sum(valid.astype(float)).clip(1)
    return stamp, k, motion


def linearize(xyz, k):
    """Pixel derivatives for left multiplication by a camera-local rigid transform."""
    projected = (k @ xyz[..., None])[..., 0]
    uv = projected[:, :2]/projected[:, 2:]
    grad = (k[:, :2]-uv[..., None]*k[:, 2:])/projected[:, 2:, None]
    return uv, np.concatenate((grad, np.cross(xyz[:, None], grad)), axis=2)


def bounded(x, limit):
    return x/np.maximum(1., np.linalg.norm(x, axis=-1, keepdims=True)/limit)


def fit_lens(obs, stamps, k, velocity):
    """IRLS on shared extrinsics, residual delay and a smooth correction per exposure."""
    n = len(stamps)
    slot = obs[:, 0].astype(int)//6
    uv, jac = linearize(obs[:, 2:5], k[slot])
    target = obs[:, 5:]-uv
    # Express the priors in metres, radians and seconds. The time term is a
    # regularized optical residual, not a measurement of a hardware clock offset.
    shared = np.array([.02]*3+[.002]*3)
    local = np.array([.008]*3+[.001]*3)
    row = np.arange(6*n)
    design = coo_matrix((np.r_[np.tile(shared, n), velocity.ravel()*.001, np.tile(local, n)],
                         (np.tile(row, 3), np.r_[row % 6, np.full(len(row), 6), 7+row])),
                        shape=(len(row), 7+len(row))).tocsr()
    dt = np.diff(stamps)*1.e-6
    first = (np.flatnonzero(dt <= .3)[:, None]*6+np.arange(6)).ravel()
    r = np.arange(len(first))
    scale = np.sqrt(.1/dt[first//6].clip(.02))
    smooth = coo_matrix((np.r_[scale, -scale], (np.tile(r, 2), np.r_[first+7, first+13])),
                        shape=(len(first), design.shape[1])).tocsr()
    prior = eye(design.shape[1])+4*(smooth.T @ smooth)
    params = np.zeros(design.shape[1])
    for _ in range(6):
        current = (design @ params).reshape(n, 6)
        diff = (jac @ current[slot, :, None])[..., 0]-target
        weights = np.where(obs[:, 1] > 0, .5, 1.)/np.sqrt(1+(diff**2).sum(1)/1.5**2)
        # Reduce to one 6x6 normal block per frame before solving the temporal system.
        block = np.zeros((n, 6, 6))
        rhs = np.zeros((n, 6))
        jt = jac.transpose(0, 2, 1)*weights[:, None, None]
        np.add.at(block, slot, jt @ jac)
        np.add.at(rhs, slot, (jt @ target[..., None])[..., 0])
        normal = design.T @ block_diag(block, format='csr') @ design
        params = spsolve(normal+12*prior, design.T @ rhs.ravel())
    params[6] = params[6].clip(-2, 2)
    delta = (design @ params).reshape(n, 6)
    delta[:, :3] = bounded(delta[:, :3], .05)
    delta[:, 3:] = bounded(delta[:, 3:], .006)
    return delta, dict(shared=(params[:6]*shared).tolist(), delay_ms=float(params[6]))


def errors(obs, k, delta):
    index = obs[:, 0].astype(int)
    xyz = obs[:, 2:5]
    uv, _ = linearize(xyz, k[index])
    rot = Rotation.from_rotvec(delta[:, 3:]).as_matrix()
    shifted = (rot[index] @ xyz[..., None])[..., 0]+delta[index, :3]
    new, _ = linearize(shifted, k[index])
    a, b = [np.linalg.norm(p-obs[:, 5:], axis=1) for p in (uv, new)]
    return dict(count=len(obs), median_px=[float(np.median(x)) for x in (a, b)],
                p90_px=[float(np.percentile(x, 90)) for x in (a, b)])


def solve(train, stamp, k, motion, names):
    delta = np.zeros_like(motion)
    info = {}
    for j, name in enumerate(names):
        selected = train[train[:, 0] % 6 == j]
        delta[:, j], info[name] = fit_lens(selected, stamp[:, j], k[:, j], motion[:, j])
    return delta.reshape(-1, 6), info


def ablations(train, held, stamp, k, motion, names):
    """Refit each control on the same training split, keeping the held correspondences fixed."""
    result = {}
    for name, points, velocity in [('without_delay', train, np.zeros_like(motion)),
                                   ('without_tracks', train[train[:, 1] == 0], motion)]:
        control, _ = solve(points, stamp, k, velocity, names)
        result[name] = errors(held, k.reshape(-1, 3, 3), control)
    return result


def save_result(out, capture, poses, model, stride, delta, info, k, train, held):
    frames = capture['frames']
    names = camera_order(frames)
    k = k.reshape(-1, 3, 3)
    for j, name in enumerate(names):
        sample = held[held[:, 0] % 6 == j]
        info[name]['held'] = errors(sample, k, delta) if len(sample) else None
    report = dict(stage=106, holdout=stride, lenses=info, training=errors(train, k, delta),
                  tracked=int(train[:, 1].sum()), held=errors(held, k, delta),
                  max_translation_m=float(np.linalg.norm(delta[:, :3], axis=1).max()),
                  max_rotation_rad=float(np.linalg.norm(delta[:, 3:], axis=1).max()))
    cams = [c for frame in frames for c in frame['cameras']]
    payload = dict(version=1, scene=capture['scene'], holdout=stride, order=names,
                   lidar_us=[f['lidar_timestamp'] for f in frames],
                   exposure_us=[c['timestamp'] for c in cams],
                   projection=[c['projection'] for c in cams],
                   poses=poses[:, :3].tolist(), static_z=model.poses[:, 0, 2].tolist(),
                   camera_delta=delta.tolist())
    (out/'registration.json').write_text(json.dumps(payload, allow_nan=False)+'\n')
    return report


def register(args):
    start = time.perf_counter()
    cv2.setNumThreads(1)
    capture = json.loads((args.scene/'cameras.json').read_text())
    frames = capture['frames']
    names = camera_order(frames)
    model = Recording(args.model, allow_aligned=True)
    poses = np.tile(np.eye(4), (len(frames), 1, 1))
    poses[:, :3] = np.loadtxt(args.scene/'poses.csv')[:, 1:].reshape(-1, 3, 4)
    stamp, k, motion = clocks(frames, poses)
    args.out.mkdir(parents=True, exist_ok=False)
    cloud = model.cloud()
    train = extract(args.scene, model, args.holdout, False, names, cloud)
    delta, info = solve(train, stamp, k, motion, names)
    # No held pixels or matches are used for fitting or selecting corrections.
    held = extract(args.scene, model, args.holdout, True, names, cloud)
    report = save_result(args.out, capture, poses, model, args.holdout, delta, info, k, train, held)
    if args.ablate:
        report['controls'] = ablations(train, held, stamp, k, motion, names)
    report.update(seconds=time.perf_counter()-start, peak_mib=torch.cuda.max_memory_allocated()/2**20)
    (args.out/'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scene', 'model', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--holdout', type=int, default=10)
    parser.add_argument('--ablate', action='store_true', help='Also evaluate without delay or temporal tracks')
    register(parser.parse_args())
