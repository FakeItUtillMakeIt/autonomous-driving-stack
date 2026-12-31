"""Evaluate two reconstructions at identical held-out sensor poses and measured pixels."""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch

if __package__:
    from .dataset import camera_matrices, observations
    from .scene import evaluate_view, frame_model, gpu, render
    from .layers import exposure_pose, quaternion_poses
    from .quality import unpack
    from .refine_actors import Recording
else:
    from dataset import camera_matrices, observations
    from scene import evaluate_view, frame_model, gpu, render
    from layers import exposure_pose, quaternion_poses
    from quality import unpack
    from refine_actors import Recording


def load(path, timestamps, stride):
    if path.suffix == '.rvgs':
        model = Recording(path, allow_aligned=True)
        if model.times.tolist() != timestamps:
            raise ValueError('Capture timestamps differ')
        # RVGS files have no holdout field. Check the fit report when present.
        model.check_holdout(stride)
        cloud = model.cloud()
        params = unpack(cloud.data)
        params.update(ids=cloud.ids, replay=gpu(model.poses), aligned=model.aligned, label=f'RVGS / {path.stem}')
        return params
    params = torch.load(path, map_location='cuda', weights_only=True)
    if params['timestamps_ns'] != timestamps:
        raise ValueError('Capture timestamps differ')
    if 'ids' in params:
        report = json.loads((path.parent/'training.json').read_text())
        run = next((r for r in report if r['steps'] == params['step']), None)
        if not run:
            raise ValueError('Unrecorded checkpoint')
        params['label'] = 'V7.1  full 1600x900' if run.get('full_resolution') else 'V7.1  mixed 800x450'
        holdout = params['holdout']
    else:
        params['label'] = 'V7'
        holdout = json.loads((path.parent/'metrics.json').read_text())['holdout']
    if holdout != stride:
        raise ValueError('Different holdout partitions')
    return params


@torch.no_grad()
def paired(models, views, actor_stride=None, *, static_stride=None):
    totals = []
    static = [frame_model(model) for model in models]
    current = list(static)
    if not (actor_stride or static_stride) and any(model.get('aligned') for model in models):
        raise ValueError('Aligned scenes require the held-out frame stride')
    for i, item in enumerate(views):
        if actor_stride and i % 6 == 0:
            frame = (1+i//6)*actor_stride-1
            current = [frame_model(model, frame) for model in models]
        elif static_stride and i % 6 == 0:
            frame = (1+i//6)*static_stride-1
            for j, model in enumerate(models):
                if model.get('aligned'):
                    current[j] = dict(static[j], xyz=static[j]['xyz']+model['replay'][frame, 0, :3])
        results = [evaluate_view(model, item) for model in current]
        _, _, _, depth, mask = results[0]
        valid = (depth > 0) & (mask > 0)
        common = valid & (results[0][2] > .7) & (results[1][2] > .7)
        # Select the same edge pixels for both models using only the held-out photograph.
        gray = cv2.cvtColor(item[2], cv2.COLOR_RGB2GRAY)
        dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, scale=1/8)
        dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, scale=1/8)
        edges = valid & torch.as_tensor(cv2.magnitude(dx, dy) >= 12, device=valid.device)
        shared_edges = common & edges
        stats = [valid.sum(), common.sum(), edges.sum(), shared_edges.sum()]
        for err, z, a, _, _ in results:
            seen = valid & (a > .7)
            error = (z-depth).abs()
            mse = err.square().mean(2)
            stats.extend([seen.sum(), (mse*valid).sum(), (mse*edges).sum(),
                          (error*seen).sum(), (error*common).sum(), (error*shared_edges).sum(),
                          ((error > 1.) & common).sum()])
        totals.append(torch.stack(stats))
    values = torch.stack(totals).double().sum(0).tolist()
    n, hits, edge_count, edge_hits = values[:4]
    if not n or not hits:
        raise ValueError('No common measured support')
    result = {'views': len(views), 'measured': int(n), 'common': int(hits), 'edges': int(edge_count),
              'common_edges': int(edge_hits)}
    reference = 'reference' if 'ids' in models[0] else 'v7'
    for i, key in enumerate((reference, 'candidate')):
        count, sse, edge_sse, dz, shared, edge_dz, outliers = values[4+7*i:11+7*i]
        result[key] = {'psnr_db': -10*math.log10(max(sse/n, 1e-12)), 'coverage': count/n,
                       'edge_psnr_db': -10*math.log10(max(edge_sse/edge_count, 1e-12)) if edge_count else None,
                       'depth_mae_m': dz/count, 'common_depth_mae_m': shared/hits,
                       'common_edge_depth_mae_m': edge_dz/edge_hits if edge_hits else None,
                       'common_depth_over_1m_fraction': outliers/hits}
    return result


def luma_ssim(a, b, *, spatial=False):
    """11x11 Gaussian SSIM on [0,1] luma, excluding the filter border."""
    def blur(img):
        return cv2.GaussianBlur(img, (11, 11), 1.5)[5:-5, 5:-5]
    x, y = (cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) for image in (a, b))
    mx, my = blur(x), blur(y)
    c1, c2 = .01**2, .03**2
    lum = (2*mx*my+c1)/(mx*mx+my*my+c1)
    structure = (2*(blur(x*y)-mx*my)+c2)/(blur(x*x)+blur(y*y)-mx*mx-my*my+c2)
    score = lum*structure
    return score if spatial else float(score.mean())


@torch.no_grad()
def full_image(models, views, frames, stride):
    """Score complete RGB images, including unobserved sky and actor silhouettes."""
    times = [f['lidar_timestamp']*1000 for f in frames]
    result = dict(views=len(views))
    for key, model in zip(('reference', 'candidate'), models):
        poses = quaternion_poses(model['replay'].cpu().numpy()) if 'replay' in model else None
        stats = []
        for i, (k, view, image, _, _) in enumerate(views):
            current = model
            if poses is not None:
                index = (1+i//6)*stride-1
                camera = frames[index]['cameras'][i % 6]
                table = exposure_pose(times, poses, index, camera['timestamp'])
                current = frame_model(dict(model, replay=gpu(table)[None]), 0)
            rgb, _, alpha = render(current, k, view, image.shape[1], image.shape[0])
            actual = rgb.clamp(0, 1).cpu().numpy()
            target = image.astype(np.float32)/255
            stats.append((np.square(actual-target).mean(), luma_ssim(actual, target),
                          float((alpha > .7).float().mean())))
        mse, ssim, coverage = np.mean(stats, axis=0)
        result[key] = dict(psnr_db=-10*math.log10(max(mse, 1.e-12)), luma_ssim=ssim, coverage=coverage)
    return result


@torch.no_grad()
def detail_sheet(scene, frame, index, models, output):
    """Show three 1:1 patches with identical content and no image resampling."""
    pose = np.eye(4)
    pose[:3] = np.loadtxt(scene/'poses.csv', ndmin=2)[index, 1:].reshape(3, 4)
    cameras = {camera['name']: camera for camera in frame['cameras']}
    snapshots = [frame_model(model, index) for model in models]
    rows = []
    for name, x, y in [('CAM_FRONT', 306, 404), ('CAM_FRONT_LEFT', 339, 368),
                       ('CAM_FRONT_RIGHT', 120, 146)]:
        cam = cameras[name]
        k, view = camera_matrices(cam, pose, 1.)
        image = cv2.imread(str(scene/cam['image']))
        if image is None or image.shape[:2] != (900, 1600):
            raise ValueError('Expected 1600x900 input')
        patches = [image[y:y+288, x:x+544]]
        for model in snapshots:
            rgb, _, _ = render(model, k, view, 1600, 900)
            patch = rgb[y:y+288, x:x+544]
            patches.append((patch.clamp(0, 1)*255).round().byte().cpu().numpy()[:, :, ::-1])
        strip = np.zeros((36, 3*544, 3), np.uint8)
        for j, label in enumerate((f'{name}  /  {index}', models[0]['label'], models[1]['label'])):
            cv2.putText(strip, label, (544*j+12, 24), cv2.FONT_HERSHEY_SIMPLEX,
                        .6, (234, 237, 240), 1, cv2.LINE_AA)
        rows.extend((strip, np.hstack(patches)))
    if not cv2.imwrite(str(output), np.vstack(rows)):
        raise OSError(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--scales', type=int, nargs='+', choices=(1, 2, 4), default=[4, 2, 1])
    parser.add_argument('--detail-frame', type=int, help='Also save 1:1 held-out crops next to the report')
    parser.add_argument('--full-image', action='store_true', help='Score all pixels at each exposure time')
    parser.add_argument('--actors', action='store_true', help='Also score moving LiDAR returns at each scale')
    parser.add_argument('--holdout', type=int, default=10,
                        help='Match the original split. RVGS files alone lack training split metadata.')
    args = parser.parse_args()
    if args.holdout < 2 or args.output.suffix != '.json' or args.output.exists():
        parser.error('Choose a holdout interval >=2 and a new .json output')
    if args.detail_frame is not None and args.output.with_suffix('.png').exists():
        parser.error('Detail image already exists')
    frames = json.loads((args.scene/'cameras.json').read_text())['frames']
    if args.detail_frame is not None and (not 0 <= args.detail_frame < len(frames)
                                           or (args.detail_frame+1) % args.holdout):
        parser.error('Choose a held-out frame')
    timestamps = [f['lidar_timestamp']*1000 for f in frames]
    models = [load(path, timestamps, args.holdout) for path in (args.reference, args.candidate)]
    if args.detail_frame is not None:
        idx = args.detail_frame
        detail_sheet(args.scene, frames[idx], idx, models, args.output.with_suffix('.png'))
    report = {}
    for scale in args.scales:
        _, _, test = observations(args.scene, scale, None, args.holdout, held_only=True)
        key = f'{1600//scale}x{900//scale}'
        report[key] = paired(models, test, static_stride=args.holdout)
        print(key, report[key], flush=True)
        if args.full_image:
            report['full_'+key] = full_image(models, test, frames, args.holdout)
            print('full_'+key, report['full_'+key], flush=True)
        del test
        if args.actors:
            _, _, test = observations(args.scene, scale, None, args.holdout, held_only=True, actors_only=True)
            if any(item[4].any() for item in test):
                key = f'moving_{key}'
                report[key] = paired(models, test, args.holdout)
                print(key, report[key], flush=True)
            del test
    with args.output.open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
