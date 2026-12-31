"""Refit vehicle-local RVGS geometry and appearance with the background frozen."""
import argparse
import json
import struct
from pathlib import Path

import cv2
import numpy as np
import torch
from gsplat import rasterization
from scipy.spatial.transform import Rotation
from torch.nn.functional import normalize

if __package__:
    from .dataset import camera_matrices, local_points, project, transform
    from .layers import exposure_pose, load_layers, move_returns, object_table, quaternion_poses, validate_layers
    from .quality import Cloud, visible
    from .scene import compose, gpu, place
else:
    from dataset import camera_matrices, local_points, project, transform
    from layers import exposure_pose, load_layers, move_returns, object_table, quaternion_poses, validate_layers
    from quality import Cloud, visible
    from scene import compose, gpu, place


class Recording:
    def __init__(self, path, *, allow_aligned=False):
        self.path = path
        with path.open('rb') as f:
            header = f.read(24)
            if len(header) != 24:
                raise ValueError('Short RVGS header')
            magic, n, frames, tracks, coeffs = struct.unpack('<8s4I', header)
            self.aligned = magic == b'RVGS0003'
            if self.aligned and not allow_aligned:
                raise ValueError('This operation requires an unaligned recording, use the original RVGS v2')
            layered = self.aligned or magic == b'RVGS0002'
            width = 7 if layered else 5
            size = 24 + frames*(8+4*width*tracks) + n*(44+12*coeffs) + tracks*layered
            if (not (layered or magic == b'RVGS0001') or not min(n, frames, tracks) or coeffs not in (4, 9, 16)
                    or path.stat().st_size != size):
                raise ValueError('Invalid RVGS header or file size')
            self.times = np.fromfile(f, '<u8', frames)
            self.ids = np.fromfile(f, '<u4', n)
            self.layers = np.fromfile(f, 'u1', tracks) if layered else None
            self.poses = np.fromfile(f, '<f4', frames*tracks*width).reshape(frames, tracks, width)
            if layered:
                validate_layers(self.layers, self.poses, aligned=self.aligned)
            self.header = header
            self.geom = np.fromfile(f, '<f4', n*10).reshape(n, 10)
            self.sh = np.fromfile(f, '<f4').reshape(n, coeffs, 3)
        self.degree = int(np.sqrt(coeffs))-1
        if (self.ids.max() >= tracks or np.any(self.ids[1:] < self.ids[:-1])
                or np.any(self.times[1:] <= self.times[:-1])):
            raise ValueError('Expected ordered V7.1 instance blocks and monotonic timestamps')

    def check_holdout(self, stride):
        report = self.path.parent/'metrics.json'
        if report.is_file() and json.loads(report.read_text()).get('holdout', stride) != stride:
            raise ValueError('Different holdout partitions')

    def cloud(self):
        # Undo the exporter covariance packing. Eigenvectors are columns of a rotation.
        cov = self.geom[:, [3, 4, 5, 4, 6, 7, 5, 7, 8]].reshape(-1, 3, 3)
        values, axes = np.linalg.eigh(cov)
        axes[:, :, 0] *= np.sign(np.linalg.det(axes))[:, None]
        q = Rotation.from_matrix(axes).as_quat()[:, [3, 0, 1, 2]]
        scale = .5*np.log(np.maximum(values, 1.e-8))
        a = self.geom[:, 9:10].clip(1.e-6, 1-1.e-6)
        data = gpu(np.hstack((self.geom[:, :3], q, scale, np.log(a/(1-a)), self.sh.reshape(len(q), -1))))
        prior = gpu(np.hstack((self.geom[:, :3], axes[:, :, 0])))
        return Cloud(data, prior, torch.as_tensor(self.ids.astype('int64'), device='cuda'))

    @torch.no_grad()
    def densify(self, cloud):
        # Split broad vehicle splats where several views still request a positional
        # correction. Allocate up to 20% extra rows per instance, never to the background.
        selected = []
        for actor in np.unique(self.ids):
            if not actor:
                continue
            lo, hi = np.searchsorted(self.ids, [actor, actor+1])
            group = slice(lo, hi)
            width = cloud.data[group, 9].exp()
            eligible = (cloud.count[group] >= 4) & (width > .045) & (cloud.data[group, 10] > -1)
            score = cloud.importance[group]*width/cloud.count[group].clamp_min(1).sqrt()
            values, rows = (eligible*score).topk((hi-lo)//5)
            selected.append(rows[values > 1.e-6]+int(lo))
        if not selected:
            return 0
        idx = torch.cat(selected)
        if not len(idx):
            return 0
        self.split_rows(cloud, idx, torch.arange(len(self.ids), device=idx.device))
        return len(idx)

    @torch.no_grad()
    def split_rows(self, cloud, idx, keep):
        # The third eigenvector is the longest axis in the unpacked covariance.
        w, x, y, z = normalize(cloud.data[idx, 3:7]).unbind(1)
        axis = torch.stack((2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y)), 1)
        offset = axis*(.55*cloud.data[idx, 9:10].exp()).clamp_max(.045)
        cloud.data[idx, 9] += np.log(.78)
        alpha = 1-(1-cloud.data[idx, 10].sigmoid()).pow(.64)
        cloud.data[idx, 10] = torch.logit(alpha, eps=1.e-5)
        base = len(self.ids)
        source = torch.cat((keep, idx))
        order = cloud.ids[source].argsort(stable=True)
        rows = source[order]
        split = torch.zeros(base+len(idx), 3, device=idx.device)
        split[idx], split[base:] = -offset, offset
        for key in ('data', 'prior', 'ids', 'count', 'importance', 'first', 'second'):
            setattr(cloud, key, getattr(cloud, key)[rows])
        shifts = torch.cat((split[keep], split[base:]))[order]
        cloud.data[:, :3] += shifts
        cloud.prior[:, :3] += shifts
        cloud.offset = int((cloud.ids == 0).sum())
        rows = rows.cpu().numpy()
        self.geom, self.sh, self.ids = self.geom[rows], self.sh[rows], self.ids[rows]
        return rows, shifts

    def save(self, path, cloud, *, static=False, joint=False):
        # Preserve every byte outside the updated primitive rows, including the pose table.
        idx = torch.where(cloud.count > 0)[0]
        rows = idx.cpu().numpy()
        if joint and (static or not np.array_equal(self.ids, cloud.ids.cpu().numpy())):
            raise ValueError('Joint export requires matching Gaussian IDs')
        if not len(rows) or (not joint and not np.all((self.ids[rows] == 0) == static)):
            raise ValueError('Expected updates only in the selected RVGS layer')
        data = cloud.data[idx].cpu().numpy()
        if not np.isfinite(data).all():
            raise ValueError('Non-finite Gaussian parameters')
        r = Rotation.from_quat(data[:, [4, 5, 6, 3]]).as_matrix()
        basis = r*np.exp(data[:, None, 7:10])
        cov = basis @ basis.transpose(0, 2, 1)
        self.geom[rows, :3] = data[:, :3]
        self.geom[rows, 3:9] = cov[:, [0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]]
        self.geom[rows, 9] = torch.sigmoid(torch.from_numpy(data[:, 10])).numpy()
        self.sh[rows] = data[:, 11:].reshape(len(rows), -1, 3)
        layered = self.poses.shape[2] == 7
        if layered:
            validate_layers(self.layers, self.poses, aligned=self.aligned)
        with path.open('xb') as out:
            magic = b'RVGS0003' if self.aligned else b'RVGS0002' if layered else b'RVGS0001'
            out.write(magic+struct.pack('<I', len(self.ids))+self.header[12:])
            self.times.tofile(out)
            self.ids.tofile(out)
            if layered:
                self.layers.tofile(out)
            self.poses.tofile(out)
            self.geom.tofile(out)
            self.sh.tofile(out)
        return len(rows)


def observations(scene, model, stride, *, layered=False, with_context=False):
    capture = json.loads((scene/'cameras.json').read_text())
    frames = capture['frames']
    boxes = json.loads((scene/'offline_boxes.json').read_text())
    poses = np.loadtxt(scene/'poses.csv', ndmin=2)
    if (len(boxes) != len(frames) or len(poses) != len(frames) or
            [f['lidar_timestamp']*1000 for f in frames] != model.times.tolist()):
        raise ValueError('RVGS timestamps and capture must match')
    excluded = {(c['name'], c['timestamp']) for f in frames[stride-1::stride] for c in f['cameras']}
    active = set(np.unique(model.ids)) - {0}
    if layered:
        tracks = model.poses.shape[1]
        layers = load_layers(scene, capture, boxes, tracks)
        if model.layers is not None and not np.array_equal(model.layers, layers):
            raise ValueError('RVGS categories differ from replay')
        model.layers = layers
        reference = quaternion_poses(np.stack([object_table(group, tracks) for group in boxes]))
        trajectory = quaternion_poses(model.poses)
        if not np.array_equal(reference[:, :, 3:].any(2), trajectory[:, :, 3:].any(2)):
            raise ValueError('RVGS instance visibility differs from replay')
        active &= set(np.flatnonzero(model.layers == 1))
    train, test = [], []
    for i, frame in enumerate(frames):
        if frame['frame_id'] != i or poses[i, 0] != i:
            raise ValueError('Mismatched pose or frame')
        # Retain the legacy size heuristic only for recordings without metadata.
        cars = {b[0]+1 for b in boxes[i] if layered or (b[4] >= 2.4 and b[5] >= 1.15)} & active
        if not cars:
            continue
        pose = np.eye(4)
        pose[:3] = poses[i, 1:].reshape(3, 4)
        points = np.fromfile(scene/f'pointcloud/{i:06d}.bin', '<f4').reshape(-1, 4)[:, :3]
        world = transform(points, pose)
        local, labels = local_points(world, boxes[i])
        held = i % stride == stride-1
        for cam in frame['cameras']:
            if not held and (cam['name'], cam['timestamp']) in excluded:
                continue
            k, view = camera_matrices(cam, pose, .5)
            points, table = world, model.poses[i]
            if layered:
                measured = exposure_pose(model.times, reference, i, cam['timestamp'])
                points = move_returns(local, labels, measured)
                table = exposure_pose(model.times, trajectory, i, cam['timestamp'])
            idx, x, y, z = project(points, k, view, 800, 450)
            depth = np.full((450, 800), np.inf, np.float32)
            np.minimum.at(depth, (y, x), z)
            front = z <= depth[y, x]+1.e-5
            for actor in cars:
                mask = front & (labels[idx] == actor)
                if mask.sum() < 6:
                    continue
                item = (i, actor, scene/cam['image'], k, view, x[mask], y[mask], z[mask], table, cam['timestamp'])
                if with_context:
                    other = front & (labels[idx] != actor)
                    item = (item, (x[other], y[other], z[other]))
                (test if held else train).append(item)
    if not train or not test:
        raise ValueError('Need visible vehicle returns in both training and holdout sets')
    return train, test


class Trajectory:
    """Shared 400 ms control points, with bounded world translation and local rotation."""
    def __init__(self, times, tracks, device='cuda'):
        self.times = times
        self.start = int(times[0])
        self.spacing = 400_000_000
        knots = (int(times[-1])-self.start)//self.spacing+2
        self.raw = torch.zeros(tracks, knots, 6, device=device, requires_grad=True)
        self.optimizer = torch.optim.Adam([self.raw], lr=.004)

    def at(self, pose, actor, timestamp):
        t = min(max((int(timestamp)-self.start)/self.spacing, 0), self.raw.shape[1]-1)
        i = min(int(t), self.raw.shape[1]-2)
        a, b = self.raw[actor, i:i+2].tanh().unbind(-2)
        delta = a.lerp(b, t-i)
        center = pose[..., :3]+.055*delta[..., :3]
        dq = torch.cat((torch.ones_like(delta[..., :1]), .012*delta[..., 3:]), -1)
        quat = compose(pose[..., 3:].reshape(-1, 4), normalize(dq.reshape(-1, 4))).reshape_as(dq)
        penalty = .002*delta.square().mean()+.004*(a-b).square().mean()
        return torch.cat((center, quat), -1), penalty

    @torch.no_grad()
    def bake(self, poses, layers):
        source = quaternion_poses(poses)
        out = torch.as_tensor(source, device=self.raw.device).clone()
        active = np.argwhere((layers == 1) & source[:, :, 3:].any(2))
        for i, actor in active:
            out[i, actor], _ = self.at(out[i, actor], actor, self.times[i])
        result = out.cpu().numpy()
        drift = np.linalg.norm(result[:, :, :3]-source[:, :, :3], axis=2)
        return result, dict(corrected=int((drift > 0).sum()), max_translation_m=float(drift.max()))


def sample(model, cloud, item, training, trajectory=None):
    i, actor, path, k, view, x, y, z, table, timestamp = item
    image = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_2)
    if image is None or image.shape[:2] != (450, 800):
        raise ValueError(str(path))
    # Render the complete local occlusion context, but only update this instance.
    x0, y0 = max(0, x.min()-16), max(0, y.min()-16)
    x1, y1 = min(800, x.max()+17), min(450, y.max()+17)
    w, h = int(x1-x0), int(y1-y0)
    k = k.copy()
    k[:2, 2] -= (x0, y0)
    k, view, objects = gpu(k), gpu(view), gpu(table)
    if trajectory is not None:
        pose, penalty = trajectory.at(objects[actor].clone(), actor, timestamp*1000)
        objects[actor] = pose
    index = visible(cloud.data, cloud.ids, objects, view, k, cloud.offset, w, h)
    ids = cloud.ids[index]
    chosen = torch.where(ids == actor)[0]
    if not len(chosen):
        return None
    data = cloud.data[index].requires_grad_(training)
    xyz, q = place(data[:, :3], data[:, 3:7], objects[ids])
    values, _, _ = rasterization(xyz, normalize(q), data[:, 7:10].exp(), data[:, 10].sigmoid(),
                                  data[:, 11:].reshape(len(index), -1, 3), view[None], k[None],
                                  w, h, near_plane=.4, far_plane=65, sh_degree=model.degree, render_mode='RGB+ED')
    target = gpu(image[y0:y1, x0:x1, ::-1].copy())/255
    err = values[0, :, :, :3]-target
    u, v = x-x0, y-y0
    dz = (values[0, v, u, 3]-gpu(z)).abs()
    if not training:
        return float(err[v, u].square().sum()), float(dz.sum()), len(z)
    support = np.zeros((h, w), np.uint8)
    support[v, u] = 1
    weights = gpu(cv2.dilate(support, np.ones((11, 11), np.uint8)))
    photo = (err.abs().mean(2)*weights).sum()/weights.sum().clamp_min(1)
    delta = data[chosen, :3]-cloud.prior[index[chosen], :3]
    loss = photo+.12*(dz/(gpu(z)+.1)).clamp_max(.5).mean()+.6*delta.square().mean()
    if trajectory is None:
        grad, = torch.autograd.grad(loss, data)
    else:
        loss = loss+1.5*err[v, u].square().mean()
        grad, pose_grad = torch.autograd.grad(loss+penalty, (data, trajectory.raw))
        trajectory.optimizer.zero_grad(set_to_none=True)
        trajectory.raw.grad = pose_grad
        trajectory.optimizer.step()
    return index[chosen], grad[chosen]


@torch.no_grad()
def metrics(model, cloud, test):
    sums = np.zeros(3)
    for item in test:
        result = sample(model, cloud, item, False)
        if result is not None:
            sums += result
    error, depth, n = sums
    if n == 0:
        raise ValueError('No evaluable vehicle')
    return dict(points=int(n), psnr_db=float(-10*np.log10(max(error/(3*n), 1.e-12))),
                depth_mae_m=float(depth/n))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', type=Path)
    parser.add_argument('model', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--densify', action='store_true', help='V7.7 split high-gradient vehicle splats after epoch one')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--holdout', type=int, default=10)
    parser.add_argument('--layered', action='store_true',
                        help='Fit vehicle SE(3) trajectories using offline_layers.json and export RVGS0002')
    args = parser.parse_args()
    if args.epochs < 1 or args.holdout < 2:
        parser.error('Expected positive epochs and a holdout stride of at least two')
    if args.densify and args.epochs < 2:
        parser.error('Densification requires a second fitting epoch')
    cv2.setNumThreads(1)
    model = Recording(args.model)
    model.check_holdout(args.holdout)
    if model.layers is not None and not args.layered:
        parser.error('Use --layered to refit an RVGS0002 recording')
    train, test = observations(args.scene, model, args.holdout, layered=args.layered)
    trajectory = Trajectory(model.times, model.poses.shape[1]) if args.layered else None
    cloud = model.cloud()
    rng = np.random.default_rng(42)
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(holdout=args.holdout, layered=args.layered, train_views=len(train),
                  held_views=len(test), instances=len({v[1] for v in train}),
                  before=metrics(model, cloud, test))
    print(report, flush=True)
    for epoch in range(args.epochs):
        for j in rng.permutation(len(train)):
            result = sample(model, cloud, train[j], True, trajectory)
            if result is not None:
                cloud.update(*result, lr=(.38 if args.layered else .55)/(epoch+1)**.5)
        if args.densify and epoch == 0:
            report['added'] = model.densify(cloud)
        print('epoch', epoch+1, flush=True)
    if trajectory is not None:
        model.poses, report['trajectory'] = trajectory.bake(model.poses, model.layers)
    dest = args.out/'vehicles.rvgs'
    report['updated'] = model.save(dest, cloud)
    del cloud, model, train
    saved = Recording(dest)
    if args.layered:
        # Rebuild exposure poses from the serialized trajectory. LiDAR support stays fixed.
        test = [(*item[:8], exposure_pose(saved.times, saved.poses, item[0], item[-1]), item[-1])
                for item in test]
    report['after'] = metrics(saved, saved.cloud(), test)
    (args.out/'metrics.json').write_text(json.dumps(report, indent=2)+'\n')
    print(report)


if __name__ == '__main__':
    main()
