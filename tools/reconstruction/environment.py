"""Fit local directional background maps and camera color gains from training exposures."""
import argparse
import json
import struct
from pathlib import Path

import cv2
import numpy as np
import torch

if __package__:
    from .compare_quality import load, luma_ssim
    from .dataset import camera_matrices
    from .layers import exposure_pose, quaternion_poses
    from .scene import frame_model, gpu, render
else:
    from compare_quality import load, luma_ssim
    from dataset import camera_matrices
    from layers import exposure_pose, quaternion_poses
    from scene import frame_model, gpu, render


W, H, STEP = 768, 160, 8


def directions(k, view, width, height):
    y, x = np.mgrid[:height, :width]
    rays = np.stack((x+.5, y+.5, np.ones_like(x)), axis=-1) @ (np.linalg.inv(k).T @ view[:3, :3])
    x, y, z = rays.transpose(2, 0, 1)
    u = ((np.arctan2(y, x)/(2*np.pi)+.5)*W).astype(int) % W
    v = ((np.arctan2(z, np.hypot(x, y))+.16)*H).astype(int)
    return v*W+u, (v >= 0) & (v < H) & (z >= -.16)


def smooth(a):
    padded = np.concatenate((a[:, -4:], a, a[:, :4]), axis=1)
    return cv2.GaussianBlur(padded, (9, 9), 1.4)[:, 4:-4]


def fit(samples, count):
    """Alternating robust weighted least squares. Small windows limit translation parallax."""
    maps = np.zeros((count, H*W, 4), np.float32)
    gains = np.ones((6, 3), np.float32)
    for step in range(3):
        acc = np.zeros_like(maps)
        num, den = np.full((6, 3), 100.), np.full((6, 3), 100.)
        for frame, camera, slots, obs, weight in samples:
            j, f = divmod(frame, STEP)
            for index, temporal in ((j, 1-f/STEP), (j+1, f/STEP)):
                if not temporal:
                    continue
                w = weight*temporal
                corrected = obs*gains[camera]
                if step:
                    expected = maps[index, slots, :3]
                    w = w*np.minimum(1., .08/(np.abs(expected-corrected).mean(1)+1.e-5))
                    num[camera] += (w[:, None]*obs*expected).sum(0)
                    den[camera] += (w[:, None]*obs**2).sum(0)
                for c in range(4):
                    acc[index, :, c] += np.bincount(slots, w if c == 3 else w*corrected[:, c],
                                                     minlength=W*H)
        for j in range(count):
            filtered = smooth(acc[j].reshape(H, W, 4)).reshape(-1, 4)
            maps[j, :, :3] = filtered[:, :3]/np.maximum(1.e-6, filtered[:, 3:])
            maps[j, :, 3] = np.minimum(1, filtered[:, 3]*4)
        if step == 1:
            gains = (num/den).clip(.88, 1.12).astype(np.float32)
    return np.rint(maps.clip(0, 1)*255).astype(np.uint8), gains


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', type=Path)
    parser.add_argument('model', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--holdout', type=int, default=10)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    frames = json.loads((args.scene/'cameras.json').read_text())['frames']
    if not 2 <= args.holdout <= len(frames):
        parser.error('Invalid split')
    times = [f['lidar_timestamp']*1000 for f in frames]
    poses = np.loadtxt(args.scene/'poses.csv', ndmin=2)
    model = load(args.model, times, args.holdout)
    trajectory = quaternion_poses(model['replay'].cpu().numpy())
    held = {(c['name'], c['timestamp']) for f in frames[args.holdout-1::args.holdout] for c in f['cameras']}
    samples, test = [], []
    order = [c['name'] for c in frames[0]['cameras']]
    for i, frame in enumerate(frames):
        if len(order) != 6 or [c['name'] for c in frame['cameras']] != order or poses[i, 0] != i:
            raise ValueError('Camera order or pose mismatch')
        pose = np.eye(4)
        pose[:3] = poses[i, 1:].reshape(3, 4)
        for j, cam in enumerate(frame['cameras']):
            reserved = (i+1) % args.holdout == 0
            if not reserved and (cam['name'], cam['timestamp']) in held:
                continue
            k, view = camera_matrices(cam, pose, .25)
            image = cv2.imread(str(args.scene/cam['image']), cv2.IMREAD_REDUCED_COLOR_4)
            if image is None or image.shape != (225, 400, 3):
                raise ValueError(cam['image'])
            target = image[:, :, ::-1].astype('f')/255
            table = exposure_pose(times, trajectory, i, cam['timestamp'])
            cloud = frame_model(dict(model, replay=gpu(table)[None]), 0)
            rgb, _, alpha = render(cloud, k, view, 400, 225)
            rgb, t = rgb.cpu().numpy(), 1-alpha.cpu().numpy()
            slots, valid = directions(k, view, 400, 225)
            if reserved:
                test.append((i, slots, valid, target, rgb, t))
                continue
            mask = valid & (t > .55)
            obs = ((target[mask]-rgb[mask])/t[mask, None]).clip(0, 1)
            samples.append((i, j, slots[mask].astype('i'), obs, t[mask]**2))
    if not any(len(s[2]) for s in samples):
        raise ValueError('No visible background')
    maps, gains = fit(samples, (len(times)-1)//STEP+2)
    scores = []
    for i, slots, valid, target, rgb, t in test:
        j, f = divmod(i, STEP)
        layer = ((STEP-f)*maps[j].astype('f')+f*maps[j+1].astype('f'))/(STEP*255)
        env = layer[slots[valid]]
        result = rgb.copy()
        result[valid] += t[valid, None]*env[:, :3]*env[:, 3:]
        scores.append([(np.mean((im-target)**2), luma_ssim(im, target))
                       for im in (rgb.clip(0, 1), result.clip(0, 1))])
    report = dict(train=len(samples), test=len(test), gains=gains.tolist(), holdout=args.holdout)
    for label, (mse, ssim) in zip(('before', 'after'), np.mean(scores, axis=0)):
        report[label] = dict(psnr_db=float(-10*np.log10(max(mse, 1.e-12))), ssim=float(ssim))
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out/'environment.bin').open('xb') as file:
        file.write(struct.pack('<8s4I', b'RVENV001', len(times), W, H, STEP))
        np.asarray(times, '<u8').tofile(file)
        gains.astype('<f4').tofile(file)
        maps[..., [2, 1, 0, 3]].tofile(file)
    (args.out/'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(report)


if __name__ == '__main__':
    main()
