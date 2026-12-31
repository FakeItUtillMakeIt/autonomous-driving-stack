"""Offline replay layers. Instance zero is the static world in every RVGS version."""
import json

import numpy as np
from scipy.spatial.transform import Rotation


LAYER_NAMES = ('static', 'vehicle', 'pedestrian', 'rider', 'other')


def load_layers(scene, capture, boxes, tracks):
    meta = json.loads((scene/'offline_layers.json').read_text())
    if (meta['version'] != 1 or meta['scene'] != capture['scene'] or
            meta['lidar_us'] != [f['lidar_timestamp'] for f in capture['frames']]):
        raise ValueError('Instance metadata belongs to a different recording')
    layers = np.full(tracks, LAYER_NAMES.index('other'), dtype=np.uint8)
    layers[0] = 0
    seen = set()
    for entry in meta['actors']:
        i = entry['id']
        if i in seen or not 0 < i < tracks or entry['layer'] not in LAYER_NAMES[1:]:
            raise ValueError('Invalid or duplicate RVGS instance metadata')
        layers[i] = LAYER_NAMES.index(entry['layer'])
        seen.add(i)
    if seen != {b[0]+1 for frame in boxes for b in frame}:
        raise ValueError('Actor metadata and replay labels differ')
    return layers


def quaternion_poses(table):
    """Convert legacy xyz/cos/sin to xyz/wxyz, preserving absent rows."""
    if table.shape[-1] == 7:
        return table
    out = np.zeros((*table.shape[:-1], 7), dtype=np.float32)
    out[..., :3] = table[..., :3]
    half = .5*np.arctan2(table[..., 4], table[..., 3])
    out[..., 3] = np.cos(half)*np.any(table[..., 3:] != 0, axis=-1)
    out[..., 6] = np.sin(half)
    return out


def exposure_pose(times_ns, poses, frame, camera_us):
    """Shortest-arc normalized interpolation from this scan, never across track gaps."""
    p = poses[frame]
    dt = int(camera_us)*1000-int(times_ns[frame])
    j = frame+(1 if dt > 0 else -1)
    if not dt or not 0 <= j < len(times_ns):
        return p
    span = abs(int(times_ns[j])-int(times_ns[frame]))
    if not abs(dt) <= span <= 250_000_000:
        return p
    q = poses[j]
    dot = (p[:, 3:]*q[:, 3:]).sum(1)
    valid = np.abs(dot) > np.cos(np.pi/6)
    result = p.copy()
    dest = q[valid].copy()
    dest[:, 3:] *= np.sign(dot[valid, None])
    result[valid] += (dest-p[valid])*(abs(dt)/span)
    result[valid, 3:] /= np.linalg.norm(result[valid, 3:], axis=1, keepdims=True)
    return result


def move_returns(local, ids, pose):
    """Move measured actor points to the exposure clock, leave the world untouched."""
    world = local.copy()
    moving = ids != 0
    t = pose[ids[moving]]
    if len(t):
        rot = Rotation.from_quat(t[:, [4, 5, 6, 3]])
        world[moving] = rot.apply(local[moving])+t[:, :3]
    return world


def object_table(boxes, count):
    # Absent objects are excluded during projection and rendering.
    table = np.zeros((count, 5), np.float32)
    table[0, 3] = 1
    for tid, x, y, z, _, _, _, yaw in boxes:
        table[tid+1] = [x, y, z, np.cos(yaw), np.sin(yaw)]
    return table


def validate_layers(layers, poses, *, aligned=False):
    if (layers[0] != 0 or (layers[1:] == 0).any() or (layers >= len(LAYER_NAMES)).any()
            or not np.isfinite(poses).all()):
        raise ValueError('Invalid RVGS layers or poses')
    norms = np.linalg.norm(poses[..., 3:], axis=-1)
    background = poses[:, 0].copy()
    if aligned:
        # V3 uses only the vertical translation of the static layer to
        # register it back into each scan's original map coordinates.
        background[1:, 2] = 0
    if (np.any((norms != 0) & (np.abs(norms-1) > 1.e-4)) or
            not np.all(background == [0, 0, 0, 1, 0, 0, 0])):
        raise ValueError('Expected unit or absent quaternions and fixed background')
