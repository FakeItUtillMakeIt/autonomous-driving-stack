"""Bake measured pedestrian articulation and rider deformation in RVGS local coordinates."""
import argparse
import json
import struct
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

if __package__:
    from .dataset import camera_matrices, local_points, transform
    from .layers import exposure_pose
    from .refine_actors import Recording
else:
    from dataset import camera_matrices, local_points, transform
    from layers import exposure_pose
    from refine_actors import Recording


def joint_transforms(joints, parents, rotvec):
    """Local SMPL axis angles to rest-to-posed matrices in the RVGS actor frame."""
    if (joints.shape != (24, 3) or parents.shape != (24,) or parents.dtype.kind not in 'iu'
            or parents[0] != -1 or rotvec.ndim != 3 or rotvec.shape[1:] != (24, 3)
            or not len(rotvec) or not np.isfinite(joints).all() or not np.isfinite(rotvec).all()):
        raise ValueError('Invalid SMPL joint recording')
    rotations = Rotation.from_rotvec(rotvec.reshape(-1, 3)).as_matrix().reshape(-1, 24, 3, 3)
    matrices = np.empty((len(rotvec), 24, 3, 4))
    for j, parent in enumerate(parents):
        pivot = joints[j]
        if j:
            if not 0 <= parent < j:
                raise ValueError('Expected parents before their child joints')
            anchor = matrices[:, parent]
            rotations[:, j] = anchor[:, :, :3] @ rotations[:, j]
            pivot = anchor[:, :, :3] @ pivot + anchor[:, :, 3]
        matrices[:, j, :, :3] = rotations[:, j]
        matrices[:, j, :, 3] = pivot - rotations[:, j] @ joints[j]
    return matrices


def skin(xyz, vertices, weights, transforms):
    """Nearest template skin weights and per-joint rest-to-posed transforms in actor space."""
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
            or weights.shape != (len(vertices), 24) or transforms.ndim != 4
            or not np.isfinite(vertices).all() or transforms.shape[1:] != (24, 3, 4)
            or not np.isfinite(transforms).all() or not np.allclose(weights.sum(1), 1, atol=.001)
            or np.any(weights < 0)):
        raise ValueError('Invalid SMPL template or skinning matrices')
    w = weights[cKDTree(vertices).query(xyz)[1]]
    homogeneous = np.column_stack((xyz, np.ones(len(xyz))))
    return np.einsum('nj,tjab,nb->tna', w, transforms, homogeneous, optimize=True)-xyz


def candidates(frame, pose, model, i):
    for camera in frame['cameras']:
        k, view = camera_matrices(camera, pose, .5)
        table = exposure_pose(model.times, model.poses, i, camera['timestamp'])
        people = []
        for actor in np.flatnonzero((model.layers == 2) & table[:, 3:].any(1)):
            center = transform(table[actor, :3], view)
            if not 2 < center[2] < 19:
                continue
            x, y, _ = k @ center/center[2]
            h = k[1, 1]*1.75/center[2]
            if .12*h < x < 800-.12*h and .25*h < y < 450-.25*h:
                rot = Rotation.from_quat(table[actor, [4, 5, 6, 3]]).as_matrix()
                people.append((actor, np.array([x, y]), h, view[:3, :3] @ rot))
        if people:
            yield camera, people


def estimate_keypoints(net, image, people):
    import torch
    result = net([torch.as_tensor(image[:, :, ::-1].copy(), device='cuda').permute(2, 0, 1).float()/255])[0]
    used = set()
    for box, key, score, confidence in zip(*(result[k].cpu().numpy() for k in
                                         ('boxes', 'keypoints', 'scores', 'keypoints_scores'))):
        if score < .72:
            continue
        center = (box[:2]+box[2:])*.5
        distances = [np.linalg.norm(center-p)/h if a not in used else np.inf for a, p, h, _ in people]
        actor, _, h, rotation = people[np.argmin(distances)]
        if min(distances) > .25 or not .55*h < box[3]-box[1] < 1.4*h:
            continue
        used.add(actor)
        # Signed sagittal flexion from the projected forward axis. Reject end-on views.
        if abs(rotation[0, 0]) < .45:
            continue
        for side in (0, 1):
            for part, joint in enumerate((11, 13, 5, 7)):
                a, b = joint+side, joint+side+2
                if min(confidence[a], confidence[b]) < 2:
                    continue
                dx, dy = key[b, :2]-key[a, :2]
                if dy < .04*h:
                    continue
                angle = np.arctan2(-dx/rotation[0, 0], dy)
                yield actor, side, part, float(np.clip(angle, -.85, .85))


def limbs(xyz, angles):
    """Gaussian weights on two linked segments per limb, with a stationary trunk."""
    result = np.zeros_like(xyz)
    x, y, z = xyz.T
    for side, sign in enumerate((1, -1)):
        for part, pivot, length, lateral in [(0, -.02, .4, .10), (2, .48, .3, .23)]:
            a, b = angles[side, part:part+2]
            if not a and not b:
                continue
            r = Rotation.from_rotvec([0, a, 0])
            upper = xyz-[0, sign*lateral, pivot]
            lower = upper+[0, 0, length]
            elbow = r.apply([0, 0, -length])+[0, 0, length]
            d1 = r.apply(upper)-upper
            d2 = Rotation.from_rotvec([0, b, 0]).apply(lower)-lower+elbow
            f = np.clip((pivot-length-z)/.12+.5, 0, 1)[:, None]
            weight = np.clip((pivot-z)/.12, 0, 1)*np.clip(.5+sign*y/.12, 0, 1)
            if part:
                weight *= np.clip((abs(y)-.12)/.1, 0, 1)*np.clip((z+.16)/.2, 0, 1)
            else:
                weight *= np.clip((.32-abs(y))/.12, 0, 1)
            result += ((1-f)*d1+f*d2)*weight[:, None]
    return result


def interpolate(times, values, limit_ms=350):
    """Smooth training evidence only, with bounded support around observations."""
    delta = (np.asarray(times, dtype=np.int64)[:, None]-np.array([v[0] for v in values], dtype=np.int64))/1e6
    weights = np.maximum(0, 1-abs(delta)/limit_ms)**2
    return (weights @ np.stack([v[1] for v in values]))/np.maximum(.22, weights.sum(1, keepdims=True))


def bake(args):
    import torch
    model = Recording(args.model)
    model.check_holdout(args.holdout)
    frames = json.loads((args.scene/'cameras.json').read_text())['frames']
    boxes = json.loads((args.scene/'offline_boxes.json').read_text())
    poses = np.loadtxt(args.scene/'poses.csv', ndmin=2)
    if (model.layers is None or [f['lidar_timestamp']*1000 for f in frames] != model.times.tolist()
            or len(boxes) != len(frames) or len(poses) != len(frames)):
        raise ValueError('Expected matching layered scene')
    net = None
    if args.keypoints:
        from torchvision.models.detection import keypointrcnn_resnet50_fpn
        net = keypointrcnn_resnet50_fpn(weights=None, weights_backbone=None, min_size=512, max_size=960)
        net.load_state_dict(torch.load(args.keypoints, map_location='cpu', weights_only=True))
        net.eval().cuda()
    rows = np.flatnonzero(np.isin(model.layers[model.ids], [2, 3]))
    ids, xyz = model.ids[rows], model.geom[rows, :3]
    offsets = np.zeros((len(frames), len(rows), 3), np.float32)
    joints, rider = defaultdict(list), defaultdict(list)
    held = {(c['name'], c['timestamp']) for f in frames[args.holdout-1::args.holdout] for c in f['cameras']}
    with torch.inference_mode():
        for i, frame in enumerate(frames):
            if (i+1) % args.holdout == 0:
                continue
            pose = np.eye(4)
            pose[:3] = poses[i, 1:].reshape(3, 4)
            if net is not None:
                for cam, people in candidates(frame, pose, model, i):
                    if (cam['name'], cam['timestamp']) in held:
                        continue
                    image = cv2.imread(str(args.scene/cam['image']), cv2.IMREAD_REDUCED_COLOR_2)
                    for actor, side, part, angle in estimate_keypoints(net, image, people):
                        joints[actor, side, part].append((cam['timestamp']*1000, angle))
            for actor in np.flatnonzero((model.layers == 3) & model.poses[i, :, 3:].any(1)):
                scan = np.fromfile(args.scene/f'pointcloud/{i:06d}.bin', '<f4').reshape(-1, 4)
                local, labels = local_points(transform(scan[:, :3], pose), boxes[i])
                body = local[(labels == actor) & (local[:, 2] > .1)]
                if len(body) >= 4:
                    rider[actor].append((int(model.times[i]), np.median(body, axis=0)))
    smpl_actors = []
    for actor in np.unique(ids):
        group = ids == actor
        smpl = args.smpl/f'{actor}.npz' if args.smpl else None
        if model.layers[actor] == 2 and smpl and smpl.is_file():
            with np.load(smpl, allow_pickle=False) as data:
                transforms = (data['transforms'] if 'transforms' in data else
                              joint_transforms(data['joints'], data['parents'], data['rotvec']))
                if not np.array_equal(model.times, data['times_ns']) or len(transforms) != len(frames):
                    raise ValueError('SMPL recording mismatch')
                offsets[:, group] = skin(xyz[group], data['vertices'], data['weights'], transforms)
                smpl_actors.append(int(actor))
        elif model.layers[actor] == 2:
            angles = np.zeros((len(frames), 2, 4))
            for (a, side, part), values in joints.items():
                if a == actor and len(values) >= 3:
                    theta = interpolate(model.times, [(t, np.array([v])) for t, v in values], 180)
                    angles[:, side, part] = theta[:, 0]*.55
            for i in np.flatnonzero(angles.any((1, 2))):
                offsets[i, group] = limbs(xyz[group], angles[i])
        elif len(rider[actor]) >= 3:
            center = np.median([v for _, v in rider[actor]], axis=0)
            delta = interpolate(model.times, [(t, v-center) for t, v in rider[actor]])
            weight = np.clip((xyz[group, 2]+.12)/.65, 0, 1)
            offsets[:, group] = delta[:, None].clip(-.12, .12)*weight[None, :, None]
    if args.smpl and not smpl_actors:
        raise ValueError('No matching pedestrian ID in supplied SMPL directory')
    offsets[~model.poses[:, ids, 3:].any(2)] = 0
    if not np.isfinite(offsets).all():
        raise ValueError('Non-finite actor deformation')
    packed = np.rint(offsets*400).clip(-127, 127).astype('i1')
    active = packed.any((0, 2))
    if not active.any():
        raise ValueError('No observed articulation. Supply keypoints or aligned SMPL data.')
    report = {name: int(np.sum(active & (model.layers[ids] == layer))) for name, layer in
              [('pedestrian_splats', 2), ('rider_splats', 3)]}
    report.update(smpl_actors=smpl_actors, clipped_offsets=int((np.abs(offsets) > 127/400).any(2).sum()),
                  joint_measurements=sum(map(len, joints.values())), rider_scans=sum(map(len, rider.values())))
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out/'motion.bin').open('xb') as file:
        file.write(struct.pack('<8s3I', b'RVART001', len(frames), len(model.ids), int(active.sum())))
        model.times.tofile(file)
        rows[active].astype('<u4').tofile(file)
        packed[:, active].tofile(file)
    (args.out/'metrics.json').write_text(json.dumps(report, indent=2)+'\n')
    print(report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', type=Path)
    parser.add_argument('model', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--keypoints', type=Path, help='Local torchvision Keypoint R-CNN weights')
    parser.add_argument('--smpl', type=Path, help='Directory of aligned 24-joint SMPL actor NPZ files')
    parser.add_argument('--holdout', type=int, default=10)
    args = parser.parse_args()
    if args.holdout < 2:
        parser.error('Invalid holdout interval')
    bake(args)
