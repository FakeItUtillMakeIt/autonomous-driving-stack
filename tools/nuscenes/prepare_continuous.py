"""Select measured 10 Hz scans and independent exposures from nuScenes sweeps."""
import argparse
import json
from bisect import bisect_left
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np

if __package__:
    from . import prepare_nuscenes_mini as nu
else:
    import prepare_nuscenes_mini as nu


def synchronize(streams):
    """Choose nearest samples on a 100 ms grid, never reuse a scan or image."""
    names = [nu.LIDAR_SENSOR, *nu.CAMERA_ORDER]
    times = {k: [row['timestamp'] for row in streams[k]] for k in names}
    if any(not t or any(b <= a for a, b in pairwise(t)) for t in times.values()):
        raise ValueError('Missing or unordered sensor stream')
    scans = times[nu.LIDAR_SENSOR]
    frames = []
    for tick in range(scans[0], scans[-1]+25001, 100000):
        frame = {}
        target = tick
        for name in names:
            t = times[name]
            j = bisect_left(t, target)
            i = min(range(max(0, j-1), min(len(t), j+1)), key=lambda x: abs(t[x]-target))
            if (abs(t[i]-target) > (30000 if name == nu.LIDAR_SENSOR else 60000)
                    or (frames and t[i] <= frames[-1][name]['timestamp'])):
                break
            frame[name] = streams[name][i]
            if name == nu.LIDAR_SENSOR:
                target = t[i]
        else:
            frames.append(frame)
    if len(frames) < 2:
        raise ValueError('Insufficient synchronized sweeps')
    return frames


def actor_layer(category):
    if category in ('vehicle.bicycle', 'vehicle.motorcycle'):
        return 'rider'
    if category.startswith('human.pedestrian.'):
        return 'pedestrian'
    if category.startswith('vehicle.'):
        return 'vehicle'
    return 'other'


def moving_boxes(table, samples, frames, origin, *, actors=None):
    """Offline labels only. Interpolate moving boxes in the first scan's world."""
    instances = {i['token']: i['category_token'] for i in table('instance')}
    classes = {c['token']: c['name'] for c in table('category')}
    tracks = defaultdict(list)
    for box in table('sample_annotation'):
        key = box['sample_token']
        if key not in samples:
            continue
        token = box['instance_token']
        if not classes[instances[token]].startswith(('vehicle.', 'human.')):
            continue
        pose = origin @ nu.make_transform(box['rotation'], box['translation'])
        w, l, h = box['size']
        tracks[token].append([samples[key], *pose[:3, 3], l, w, h, np.arctan2(pose[1, 0], pose[0, 0])])
    times = np.array([f[nu.LIDAR_SENSOR]['timestamp'] for f in frames])
    result = [[] for _ in frames]
    for tid, (token, track) in enumerate(tracks.items()):
        rows = np.array(sorted(track))
        if np.linalg.norm(np.ptp(rows[:, 1:3], axis=0)) < .5:
            continue
        rows[:, -1] = np.unwrap(rows[:, -1])
        t = rows[:, 0]
        values = np.stack([np.interp(times, t, v) for v in rows[:, 1:].T], axis=1)
        active = np.flatnonzero((times >= t[0]-50000) & (times <= t[-1]+50000))
        if actors is not None and len(active):
            category = classes[instances[token]]
            actors.append(dict(id=tid+1, token=token, category=category, layer=actor_layer(category)))
        for i in active:
            result[i].append([tid, *values[i].tolist()])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.home()/'dataset/nuscenes')
    parser.add_argument('--scene', default='scene-0103')
    parser.add_argument('--out', type=Path, default=Path('data/replay/continuous'))
    parser.add_argument('--layers-only', action='store_true',
                        help='Verify an existing replay and add only its offline instance metadata')
    args = parser.parse_args()
    root = args.root.resolve()
    meta = nu.find_meta_dir(root)

    def table(name):
        return nu.load_table(meta, name)

    scene = next(s for s in table('scene') if s['name'] == args.scene)
    samples = table('sample')
    clock = {s['token']: s['timestamp'] for s in samples if s['scene_token'] == scene['token']}
    sensors = {s['token']: s['channel'] for s in table('sensor')}
    calib = table('calibrated_sensor')
    cs = {s['token']: s for s in calib}
    streams = defaultdict(list)
    for row in table('sample_data'):
        if row['sample_token'] in clock:
            channel = sensors[cs[row['calibrated_sensor_token']]['sensor_token']]
            streams[channel].append(row)
    for rows in streams.values():
        rows.sort(key=lambda row: row['timestamp'])
    frames = synchronize(streams)
    poses = table('ego_pose')
    first = frames[0][nu.LIDAR_SENSOR]
    pose = next(p for p in poses if p['token'] == first['ego_pose_token'])
    world = nu.make_transform(pose['rotation'], pose['translation'])
    world[:3, 3] += world[:3, :3] @ cs[first['calibrated_sensor_token']]['translation']
    actors = []
    labels = moving_boxes(table, clock, frames, nu.invert_rigid(world), actors=actors)
    dest = args.out/args.scene
    timestamps = [f[nu.LIDAR_SENSOR]['timestamp'] for f in frames]
    if args.layers_only:
        capture = json.loads((dest/'cameras.json').read_text())
        if (capture['scene'] != args.scene or
                timestamps != [f['lidar_timestamp'] for f in capture['frames']] or
                labels != json.loads((dest/'offline_boxes.json').read_text())):
            raise ValueError('Existing replay does not match raw annotations and timestamps')
    else:
        nu.process_scene(root, args.out, scene, samples, {}, calib, poses, synchronized=frames)
        (dest/'offline_boxes.json').write_text(json.dumps(labels, allow_nan=False))
    layers = dict(version=1, scene=args.scene, lidar_us=timestamps, actors=actors)
    (dest/'offline_layers.json').write_text(json.dumps(layers, indent=2)+'\n')
    dt = np.diff([f[nu.LIDAR_SENSOR]['timestamp'] for f in frames])/1000
    print(f'{1000/dt.mean():.3f} Hz, max gap {dt.max():.2f} ms, gaps >150 ms: {(dt > 150).sum()}')


if __name__ == '__main__':
    main()
