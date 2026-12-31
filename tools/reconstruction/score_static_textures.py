"""Evaluate the native static scene against held cameras, without any live image inputs."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .dataset import observations
    from .refine_actors import Recording
    from .score_vehicle_textures import load_pair, render
else:
    from dataset import observations
    from refine_actors import Recording
    from score_vehicle_textures import load_pair, render


def accumulate(stats, pair, photo, mask, depth, height):
    """Use only target data to define support. Count transparent holes as errors."""
    gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    dx, dy = (cv2.Sobel(gray, cv2.CV_32F, a, 1-a, scale=1/8) for a in (0, 1))
    edge = cv2.magnitude(dx, dy) >= 12
    hits = (depth > 0) & mask
    ground = hits & (np.abs(height) < .40)
    error = np.square((pair.astype(np.float32)-photo)/255).mean(3)
    for name, selected in (('measured', hits), ('edges', hits & edge), ('near_ground', ground),
                           ('above_ground', hits & ~ground), ('all_static_pixels', mask)):
        entry = stats.setdefault(name, np.zeros(3))
        entry[0] += selected.sum()
        entry[1:] += error[:, selected].sum(1, dtype=np.float64)


def scores(stats):
    return {name: dict(pixels=int(n), reference_db=float(-10*np.log10(max(a/n, 1.e-12))),
                       candidate_db=float(-10*np.log10(max(b/n, 1.e-12))))
            for name, (n, a, b) in stats.items() if n}


def evaluate(lib, scene, frames, stride, preview_frame):
    _, _, held = observations(scene, 2, None, stride, held_only=True, align_masks=True)
    poses = np.loadtxt(scene/'poses.csv', ndmin=2)[:, 1:].reshape(-1, 3, 4)
    y, x = np.mgrid[:450, :800]
    pixels = np.stack((x+.5, y+.5, np.ones_like(x)), axis=2)
    totals, preview = {}, []
    for i, (k, view, image, mask, depth) in enumerate(held):
        frame = (1+i//6)*stride-1
        stamp = frames[frame]['lidar_timestamp']*1000
        camera = frames[frame]['cameras'][i % 6]
        pair = render(lib, k, view, frame, stamp, camera['timestamp']*1000-stamp, pixels)
        target = np.ascontiguousarray(image[:, :, ::-1])
        # Estimate height relative to the instantaneous sensor-footprint plane.
        ground_z = poses[frame, 2, 3]-frames[frame]['lidar_translation'][2]
        row = np.linalg.inv(view)[2]
        height = depth*(pixels @ (row[:3] @ np.linalg.inv(k)))+row[3]-ground_z
        accumulate(totals, pair, target, mask > 0, depth, height)
        if frame == preview_frame and camera['name'].startswith('CAM_FRONT'):
            preview.append(np.hstack((target, *pair)))
    if not preview or not totals['measured'][0]:
        raise ValueError('Need a front camera and held static returns')
    return dict(views=len(held), **scores(totals)), np.vstack(preview)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scene', 'model', 'atlas', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--reference', type=Path, help='Defaults to the same model without static textures')
    parser.add_argument('--holdout', type=int, default=10)
    parser.add_argument('--frame', type=int, help='Held scan index for the preview')
    parser.add_argument('--build', type=Path, default=Path('build'))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    frames = json.loads((args.scene/'cameras.json').read_text())['frames']
    if args.frame is None:
        args.frame = args.holdout-1
    if (args.out.exists() or not 2 <= args.holdout <= len(frames) or
            args.frame not in range(args.holdout-1, len(frames), args.holdout)):
        parser.error('Choose a new output directory, a valid holdout and a held preview frame')
    for path in (args.model, args.reference):
        if path is not None:
            model = Recording(path, allow_aligned=True)
            model.check_holdout(args.holdout)
            if model.times.tolist() != [f['lidar_timestamp']*1000 for f in frames]:
                parser.error('Recording and scene clocks differ')
    metrics = args.atlas.parent/'metrics.json'
    if metrics.exists() and json.loads(metrics.read_text()).get('holdout', args.holdout) != args.holdout:
        parser.error('Atlas and evaluation split differ')
    lib = load_pair(args.build, args.model, args.atlas, surfaces=True, reference=args.reference)
    report, preview = evaluate(lib, args.scene, frames, args.holdout, args.frame)
    report.update(holdout=args.holdout, frame=args.frame, model=str(args.model), atlas=str(args.atlas),
                  reference=str(args.reference or args.model), columns=['camera', 'reference', 'candidate'])
    args.out.mkdir(parents=True)
    if not cv2.imwrite(str(args.out/'comparison.png'), preview):
        raise IOError('Failed to save preview')
    (args.out/'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(report)


if __name__ == '__main__':
    main()
