"""Calibrated static RGB-D observations for offline scene fitting."""
import itertools
import json

import cv2
import numpy as np
from scipy.spatial import cKDTree

if __package__:
    from .layers import exposure_pose, object_table, quaternion_poses
else:
    from layers import exposure_pose, object_table, quaternion_poses


def transform(x, mat):
    return x @ mat[:3, :3].T + mat[:3, 3]


def camera_matrices(camera, pose, scale):
    # P already compensates for motion between each exposure and the scan.
    p = np.array(camera['projection']).reshape(3, 4) @ np.linalg.inv(pose)
    k, r, center = cv2.decomposeProjectionMatrix(p)[:3]
    k /= k[2, 2]
    view = np.eye(4)
    view[:3, :3] = r
    view[:3, 3] = -r @ (center[:3, 0]/center[3, 0])
    # gsplat pixel centres are half-integer.
    k[:2, 2] += .5
    k[:2] *= scale
    return k, view


def project(x, k, view, width, height):
    q = transform(x, k @ view[:3])
    z = q[:, 2]
    i = np.flatnonzero((z > 1.) & (z < 60) & (q[:, 0] >= 0) & (q[:, 0] < width*z)
                       & (q[:, 1] >= 0) & (q[:, 1] < height*z))
    uv = (q[i, :2]/z[i, None]).astype(int)
    return i, uv[:, 0], uv[:, 1], z[i]


def local_points(world, boxes):
    # ID 0 denotes static world. Moving instances use object-local coordinates.
    ids = np.zeros(len(world), np.int32)
    xyz = world.copy()
    for tid, x, y, z, length, width, height, yaw in boxes:
        idx = np.flatnonzero(np.abs(world[:, 0]-x) < length+width)
        c, s = np.cos(yaw), np.sin(yaw)
        local = (world[idx]-[x, y, z]) @ [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        inside = (np.abs(local) < np.array([length, width, height])*.5+[.07, .07, .02]).all(1)
        ids[idx[inside]] = tid+1
        xyz[idx[inside]] = local[inside]
    return xyz, ids


def static_scan(world, boxes):
    keep = np.ones(len(world), bool)
    corners = []
    for _, x, y, z, l, w, h, yaw in boxes:
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        extent = np.array([l, w, h])*.5 + [.32, .28, .1]
        center = np.array([x, y, z])
        near = np.flatnonzero(np.abs(world[:, 0]-x) <= extent[0]+extent[1])
        local = (world[near]-center) @ rotation
        keep[near] &= np.any(np.abs(local) > extent, axis=1)
        cube = np.array(list(itertools.product([-1, 1], repeat=3)))
        corners.append((cube*extent) @ rotation.T + center)
    return world[keep], np.array(corners).reshape(-1, 8, 3)


def observations(scene, scale, limit, stride, held_only=False, actors_only=False, *, exclude_repeats=False,
                 align_masks=False, height_offsets=None):
    if actors_only and not held_only:
        raise ValueError("Actor masks are for held-out evaluation only")
    frames = json.loads((scene/'cameras.json').read_text())['frames'][:limit]
    boxes = json.loads((scene/'offline_boxes.json').read_text())
    poses = np.loadtxt(scene/'poses.csv', ndmin=2)
    if len(frames) < stride or len(boxes) < len(frames) or len(poses) < len(frames):
        raise ValueError('Insufficient frames, poses or moving masks')
    if height_offsets is not None and (len(height_offsets) != len(frames) or actors_only
                                       or not np.isfinite(height_offsets).all()):
        raise ValueError('Height alignment requires one finite offset per frame and static observations')
    if align_masks:
        tracks = 2+max((b[0] for group in boxes for b in group), default=-1)
        tables = quaternion_poses(np.stack([object_table(group, tracks) for group in boxes[:len(frames)]]))
        times = [f['lidar_timestamp']*1000 for f in frames]
    excluded = set()
    if exclude_repeats:
        excluded = {(c['name'], c['timestamp']) for f in frames[stride-1::stride] for c in f['cameras']}
    train, test, samples = [], [], []
    width, height = 1600//scale, 900//scale
    flags = {1: cv2.IMREAD_COLOR, 2: cv2.IMREAD_REDUCED_COLOR_2, 4: cv2.IMREAD_REDUCED_COLOR_4}
    for index, frame in enumerate(frames):
        if frame['frame_id'] != index or poses[index, 0] != index or len(frame['cameras']) != 6:
            raise ValueError('Mismatched frames')
        held = index % stride == stride-1
        if held_only and not held:
            continue
        pose = np.eye(4)
        pose[:3] = poses[index, 1:].reshape(3, 4)
        points = np.fromfile(scene/f'pointcloud/{index:06d}.bin', '<f4').reshape(-1, 4)[:, :3]
        world = transform(points, pose)
        if actors_only:
            _, actors = local_points(world, boxes[index])
            xyz, corners = world, np.empty((0, 8, 3))
        else:
            xyz, corners = static_scan(world, boxes[index])
        for cam in frame['cameras']:
            if not held and excluded and (cam['name'], cam['timestamp']) in excluded:
                continue
            k, view = camera_matrices(cam, pose, 1/scale)
            image = cv2.imread(str(scene/cam['image']), flags[scale])
            if image is None or image.shape[:2] != (height, width):
                raise ValueError(cam['image'])
            mask = np.ones((height, width), np.uint8)
            masks = corners
            if align_masks and len(corners):
                exposure = exposure_pose(times, tables, index, cam['timestamp'])
                aligned = []
                for box in boxes[index]:
                    t = exposure[box[0]+1]
                    aligned.append([box[0], *t[:3], *box[4:7], 2*np.arctan2(t[6], t[3])])
                # Discard either silhouette to avoid fitting moving edges into the world.
                _, moved = static_scan(np.empty((0, 3)), aligned)
                masks = np.concatenate((corners, moved))
            for q in transform(masks, k @ view[:3]):
                if q[:, 2].min() > .2:
                    uv = (q[:, :2]/q[:, 2:]).astype(np.int32)
                    cv2.fillConvexPoly(mask, cv2.convexHull(uv), 0)
            ids, x, y, z = project(xyz, k, view, width, height)
            depth = np.full((height, width), np.inf, np.float32)
            np.minimum.at(depth, (y, x), z)
            if actors_only:
                # Take only moving returns that win the all-scan z buffer.
                mask.fill(0)
                front = (actors[ids] != 0) & (z <= depth[y, x]+1e-5)
                mask[y[front], x[front]] = 1
            good = (mask[y, x] > 0) & (z <= depth[y, x]+.04)
            depth[~np.isfinite(depth) | (mask == 0)] = 0
            # A common vertical translation of the scan and lens preserves all
            # projected pixels, dynamic masks and camera-space depth targets.
            if height_offsets is not None:
                view[:3, 3] -= height_offsets[index]*view[:3, 2]
            if not held:
                points = xyz[ids[good]]
                if height_offsets is not None:
                    points[:, 2] += height_offsets[index]
                samples.append(np.column_stack((points, image[y[good], x[good], ::-1]/255)).astype('f'))
            (test if held else train).append((k, view, image[:, :, ::-1].copy(), mask, depth))
    if not held_only and not train:
        raise ValueError('No training exposures remain outside the holdout')
    return (None if held_only else np.concatenate(samples)), train, test


def seed_cloud(samples, budget, rng):
    # Bound the number of primitive centres per voxel before fitting local planes.
    order = rng.permutation(len(samples))
    keys = np.floor(samples[order, :3]*12).astype(np.int32)
    _, first = np.unique(keys.view('V12').ravel(), return_index=True)
    cloud = samples[order[rng.choice(first, min(len(first), budget), replace=False)]]
    if len(cloud) < 12:
        raise ValueError('Too few visible LiDAR returns')
    xyz = cloud[:, :3]
    d, idx = cKDTree(xyz).query(xyz, k=12, workers=4)
    delta = xyz[idx]-xyz[:, None]
    _, axes = np.linalg.eigh(delta.transpose(0, 2, 1) @ delta)
    normal = axes[:, :, 0]
    normal[normal[:, 2] < 0] *= -1
    r = np.clip(d[:, 4]*.65, .035, .24)
    return cloud, normal, r
