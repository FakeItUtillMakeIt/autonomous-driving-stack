"""Build an asynchronous nuScenes training cache without reading the held-out scans/images."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.nuscenes.prepare_continuous import moving_boxes, nu
from tools.reconstruction.dataset import local_points, project, transform


def training_rows(rows, frames, stride):
    """Split by original sensor identity, before nearest-neighbour pairing."""
    held = frames[stride-1::stride]
    excluded = {(nu.LIDAR_SENSOR, f['lidar_timestamp']) for f in held}
    excluded.update((c['name'], c['timestamp']) for f in held for c in f['cameras'])
    keys = [(k, r['timestamp']) for k, r in rows]
    if len(keys) != len(set(keys)) or not excluded.issubset(keys) or len(excluded) != len(held)*7:
        raise ValueError('Held-out sensors do not match the raw capture')
    train = [row for row, key in zip(rows, keys) if key not in excluded]
    return train


def object_table(boxes, count):
    # Absent objects are excluded during projection and rendering.
    table = np.zeros((count, 5), np.float32)
    table[0, 3] = 1
    for tid, x, y, z, _, _, _, yaw in boxes:
        table[tid+1] = [x, y, z, np.cos(yaw), np.sin(yaw)]
    return table


def world_points(xyz, ids, table):
    t = table[ids]
    x, y, z = xyz.T
    result = np.column_stack((x*t[:, 3]-y*t[:, 4], x*t[:, 4]+y*t[:, 3], z)) + t[:, :3]
    return result, (t[:, 3:] != 0).any(1)


def prepare(scene, root, out, stride=10):
    meta = nu.find_meta_dir(root)

    def table(name):
        return nu.load_table(meta, name)

    capture = json.loads((scene/'cameras.json').read_text())
    frames = capture['frames']
    if stride < 2 or len(frames) < stride:
        raise ValueError('Invalid holdout interval')
    token = next(s['token'] for s in table('scene') if s['name'] == capture['scene'])
    clock = {s['token']: s['timestamp'] for s in table('sample') if s['scene_token'] == token}
    sensors = {s['token']: s['channel'] for s in table('sensor')}
    cs = {s['token']: s for s in table('calibrated_sensor')}
    poses = {s['token']: nu.make_transform(s['rotation'], s['translation']) for s in table('ego_pose')}
    rows = []
    for row in table('sample_data'):
        if row['sample_token'] in clock:
            name = sensors[cs[row['calibrated_sensor_token']]['sensor_token']]
            if name in nu.CAMERA_ORDER or name == nu.LIDAR_SENSOR:
                rows.append((name, row))
    rows.sort(key=lambda pair: pair[1]['timestamp'])
    if not rows or not all(f['frame_id'] == i for i, f in enumerate(frames)):
        raise ValueError('Empty capture or nonconsecutive frames')
    first = next(r for k, r in rows if k == nu.LIDAR_SENSOR and r['timestamp'] == frames[0]['lidar_timestamp'])
    origin = poses[first['ego_pose_token']].copy()
    origin[:3, 3] += origin[:3, :3] @ cs[first['calibrated_sensor_token']]['translation']
    inv = nu.invert_rigid(origin)
    train = training_rows(rows, frames, stride)
    labels = moving_boxes(table, clock, [{nu.LIDAR_SENSOR: r} for _, r in train], inv)
    replay = json.loads((scene/'offline_boxes.json').read_text())
    if len(replay) != len(frames):
        raise ValueError('Moving labels and capture lengths differ')
    count = 2+max((box[0] for group in labels+replay for box in group), default=-1)
    out.mkdir(parents=True, exist_ok=False)
    np.save(out/'replay.npy', np.stack([object_table(b, count) for b in replay]))
    scans, cameras = [], []
    for (name, row), boxes in zip(train, labels):
        calib = cs[row['calibrated_sensor_token']]
        pose = inv @ poses[row['ego_pose_token']] @ nu.make_transform(calib['rotation'], calib['translation'])
        if name == nu.LIDAR_SENSOR:
            points = np.fromfile(root/row['filename'], '<f4').reshape(-1, 5)[:, :3]
            xyz, ids = local_points(transform(points, pose), boxes)
            scans.append((row['timestamp'], xyz.astype('f'), ids))
        else:
            cameras.append((name, row, np.array(calib['camera_intrinsic']), nu.invert_rigid(pose),
                            object_table(boxes, count)))
    times = np.array([t for t, _, _ in scans])
    used = set()
    samples, records = [], []
    images = np.lib.format.open_memmap(out/'rgb.npy', mode='w+', dtype='uint8',
                                      shape=(len(cameras), 900, 1600, 3))
    for i, (name, row, k, view, objects) in enumerate(cameras):
        image = cv2.imread(str(root/row['filename']))
        if image is None or image.shape != (900, 1600, 3):
            raise ValueError(row['filename'])
        images[i] = image[:, :, ::-1]
        k[:2, 2] += .5
        matches = np.flatnonzero(abs(times-row['timestamp']) <= 75000)
        hits = []
        for j in matches:
            _, xyz, ids = scans[j]
            world, valid = world_points(xyz, ids, objects)
            idx, x, y, z = project(world, k, view, 1600, 900)
            keep = valid[idx]
            hits.append(np.column_stack((x[keep], y[keep], z[keep], xyz[idx[keep]], ids[idx[keep]])))
            used.add(int(j))
        hits = np.concatenate(hits) if hits else np.empty((0, 7))
        if len(hits):
            x, y = hits[:, :2].astype(int).T
            # Reject background returns behind foreground edges before sampling RGB.
            buf = np.full((225, 400), 100., np.float32)
            np.minimum.at(buf, (y//4, x//4), hits[:, 2])
            near = cv2.erode(buf, np.ones((3, 3), np.uint8))[y//4, x//4]
            good = hits[:, 2] <= near*1.035+.18
            samples.append(np.column_stack((hits[good, 3:6], image[y[good], x[good], ::-1]/255,
                                            hits[good, 6])).astype('f'))
        np.save(out/f'{i}.npy', hits[:, :3].astype('f'))
        records.append((k, view, objects))
    images.flush()
    for key, values in zip(('intrinsics', 'views', 'objects'), zip(*records)):
        np.save(out/f'{key}.npy', np.array(values, dtype='f'))
    np.save(out/'samples.npy', np.concatenate(samples))
    report = {'scene': capture['scene'], 'holdout': stride, 'scans': len(scans), 'used_scans': len(used),
              'images': len(cameras), 'instances': count-1, 'samples': sum(map(len, samples)),
              'timestamps_ns': [f['lidar_timestamp']*1000 for f in frames]}
    (out/'capture.json').write_text(json.dumps(report))
    print({k: v for k, v in report.items() if k != 'timestamps_ns'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--root', type=Path, default=Path.home()/'dataset/nuscenes')
    parser.add_argument('--holdout', type=int, default=10)
    args = parser.parse_args()
    prepare(args.scene, args.root, args.out, args.holdout)
