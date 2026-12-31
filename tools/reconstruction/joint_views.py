"""Calibrated RGB-D supervision and RVENV001/002 sampling for V10 fitting and scoring."""
import json
import struct
from typing import NamedTuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .dataset import camera_matrices, local_points, project, transform
from .environment import H, STEP, W
from .layers import exposure_pose, load_layers, move_returns, object_table, quaternion_poses
from .refine_geometry import groups


class View(NamedTuple):
    frame: int
    stamp: int
    camera: str
    k: np.ndarray
    view: np.ndarray
    rgb: np.ndarray
    depth: np.ndarray
    layer: np.ndarray


def views(scene, model, stride, *, held, registration=None):
    """Keep target depths and instance labels independent of learned pose corrections."""
    capture = json.loads((scene/'cameras.json').read_text())
    frames = capture['frames']
    poses = np.loadtxt(scene/'poses.csv', ndmin=2)
    boxes = json.loads((scene/'offline_boxes.json').read_text())
    if (not model.aligned or not 2 <= stride <= len(frames) or len(boxes) != len(frames)
            or not np.array_equal(poses[:, 0], np.arange(len(frames)))
            or model.times.tolist() != [f['lidar_timestamp']*1000 for f in frames]
            or not np.array_equal(model.layers, load_layers(scene, capture, boxes, len(model.layers)))):
        raise ValueError('Expected aligned RVGS v3 and matching scene, clock and layers')
    model.check_holdout(stride)
    train = set(groups(frames, stride))
    labels = quaternion_poses(np.stack([object_table(b, len(model.layers)) for b in boxes]))
    if not np.array_equal(labels[:, :, 3:].any(2), model.poses[:, :, 3:].any(2)):
        raise ValueError('Mismatched actor visibility')
    for i, frame in enumerate(frames):
        if frame['frame_id'] != i or len(frame['cameras']) != 6:
            raise ValueError('Invalid sensor sequence')
        if held != ((i+1) % stride == 0):
            continue
        pose = np.eye(4)
        pose[:3] = poses[i, 1:].reshape(3, 4)
        scan = np.fromfile(scene/f'pointcloud/{i:06d}.bin', '<f4').reshape(-1, 4)
        local, ids = local_points(transform(scan[:, :3], pose), boxes[i])
        for cam in frame['cameras']:
            key = i, cam['name'], cam['timestamp']
            if not held and key not in train:
                continue
            k, view = camera_matrices(cam, pose, .5, None if held else registration)
            image = cv2.imread(str(scene/cam['image']), cv2.IMREAD_REDUCED_COLOR_2)
            if image is None or image.shape != (450, 800, 3):
                raise ValueError(cam['image'])
            table = exposure_pose(model.times, labels, i, cam['timestamp'])
            world = move_returns(local, ids, table)
            idx, x, y, z = project(world, k, view, 800, 450)
            depth = np.full((450, 800), np.inf, np.float32)
            np.minimum.at(depth, (y, x), z)
            nearest = z <= depth[y, x]+1.e-5
            layer = np.zeros_like(depth, dtype=np.uint8)
            layer[y[nearest], x[nearest]] = model.layers[ids[idx[nearest]]]
            depth[~np.isfinite(depth)] = 0
            yield View(i, cam['timestamp'], cam['name'], k, view,
                       image[:, :, ::-1].copy(), depth, layer)


def ray_grid(k, view, width, height):
    y, x = torch.meshgrid(torch.arange(height, device=k.device)+.5,
                          torch.arange(width, device=k.device)+.5, indexing='ij')
    rays = torch.stack((x, y, torch.ones_like(x)), -1) @ (torch.linalg.inv(k).T @ view[:3, :3])
    x, y, z = rays.unbind(-1)
    # One wrap texel on each side, matching the CUDA bilinear sampler.
    u = torch.atan2(y, x)/torch.pi*W/(W+2)
    v = (torch.atan2(z, torch.hypot(x, y))+.16)*2-1
    return torch.stack((u, v), -1)[None]


class Environment:
    """Time-local RGB maps, with fixed observation confidence and camera gains."""
    def __init__(self, path, times, stride, device='cuda'):
        report = json.loads((path.parent/'metrics.json').read_text())
        if report['holdout'] != stride:
            raise ValueError('Environment split differs')
        self.times = np.asarray(times, '<u8')
        count = (len(times)-1)//STEP+2
        with path.open('rb') as stream:
            magic = stream.read(8)
            gains = len(times)*18 if magic == b'RVENV002' else 18
            if (magic not in (b'RVENV001', b'RVENV002')
                    or stream.read(16) != struct.pack('<4I', len(times), W, H, STEP)
                    or not np.array_equal(np.fromfile(stream, '<u8', len(times)), times)
                    or path.stat().st_size != 24+8*len(times)+4*gains+count*H*W*4):
                raise ValueError('Environment clock or dimensions differ')
            self.gains = np.fromfile(stream, '<f4', gains).reshape(-1, 6, 3)
            if not ((self.gains >= .5) & (self.gains <= 2)).all():
                raise ValueError('Invalid camera gains')
            bgra = np.fromfile(stream, 'u1').reshape(count, H, W, 4)
        rgba = torch.as_tensor(bgra[..., [2, 1, 0, 3]], device=device).permute(0, 3, 1, 2).float()/255
        self.confidence = rgba[:, 3:]
        self.colors = [torch.nn.Parameter(rgb.contiguous()) for rgb in rgba[:, :3]]

    def sample(self, frame, grid):
        j, f = divmod(frame, STEP)
        rgb = (self.colors[j]*self.confidence[j]).lerp(
            self.colors[j+1]*self.confidence[j+1], f/STEP)
        wrapped = F.pad(rgb[None], (1, 1, 0, 0), mode='circular')
        return F.grid_sample(wrapped, grid, align_corners=False)[0].permute(1, 2, 0)

    @torch.no_grad()
    def save(self, path):
        colors = torch.stack(self.colors)
        if not torch.isfinite(colors).all():
            raise ValueError('Non-finite environment')
        rgba = torch.cat((colors, self.confidence), 1).clamp(0, 1).mul(255).round().byte()
        if (self.gains.shape not in ((1, 6, 3), (len(self.times), 6, 3))
                or not ((self.gains >= .5) & (self.gains <= 2)).all()):
            raise ValueError('Invalid camera gains')
        magic = b'RVENV001' if len(self.gains) == 1 else b'RVENV002'
        with path.open('xb') as stream:
            stream.write(struct.pack('<8s4I', magic, len(self.times), W, H, STEP))
            self.times.tofile(stream)
            self.gains.astype('<f4', copy=False).tofile(stream)
            rgba[:, [2, 1, 0, 3]].permute(0, 2, 3, 1).cpu().numpy().tofile(stream)
