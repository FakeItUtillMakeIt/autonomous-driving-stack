"""V10 paired sensor-view metrics for aligned RVGS and RVENV001 bundles."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from .compare_quality import load, luma_ssim
from .joint_views import Environment, ray_grid, views
from .layers import exposure_pose
from .refine_actors import Recording
from .scene import frame_model, gpu, render


class Scores:
    def __init__(self):
        self.sums = {}
        self.images = 0

    def add(self, item, rgb, alpha, z, background):
        target = item.rgb.astype('f')/255
        raw = rgb.clip(0, 1)
        result = (rgb+(1-alpha[..., None])*background).clip(0, 1)
        self.images += 1
        mse = np.square(result-target).mean(2)
        ssim = luma_ssim(result, target, spatial=True)
        hit = item.depth > 0
        upper = np.broadcast_to(np.arange(len(hit))[:, None] < len(hit)//2, hit.shape)
        static = hit & (item.layer == 0)
        regions = dict(full=np.ones_like(hit), upper=upper, lower=~upper, static_hits=static,
                       far_static_hits=static & (item.depth >= 20), vehicle_hits=item.layer == 1,
                       moving_hits=item.layer > 0)
        for name, mask in regions.items():
            valid = mask[5:-5, 5:-5]
            values = np.array([mask.sum(), mse[mask].sum(dtype='d'), valid.sum(),
                               ssim[valid].sum(dtype='d'), (alpha[mask] > .7).sum()])
            self.sums[name] = self.sums.get(name, 0)+values
        self.sums['raw'] = self.sums.get('raw', 0)+float(np.square(raw-target).mean())
        self.sums['depth'] = self.sums.get('depth', 0)+float(np.abs(z[hit]-item.depth[hit]).sum())
        return result

    def report(self):
        def db(mse):
            return float(-10*np.log10(max(1.e-12, mse)))
        if not self.images:
            raise ValueError('No exposures to score')
        report = dict(images=self.images, raw_psnr_db=db(self.sums['raw']/self.images))
        for key, values in self.sums.items():
            if key in ('raw', 'depth'):
                continue
            n, sse, n_valid, ssim, coverage = values
            report[key] = dict(pixels=int(n), psnr_db=db(sse/n) if n else None,
                               luma_ssim=float(ssim/n_valid) if n_valid else None,
                               coverage=float(coverage/n) if n else None)
        count = report['static_hits']['pixels']+report['moving_hits']['pixels']
        report['depth_mae_m'] = self.sums['depth']/count if count else None
        return report


@torch.no_grad()
def compare(args):
    cv2.setNumThreads(1)
    reference = Recording(args.reference, allow_aligned=True)
    times = reference.times.tolist()
    if not 2 <= args.holdout <= len(times):
        raise ValueError('Invalid holdout interval')
    models = [load(path, times, args.holdout) for path in (args.reference, args.candidate)]
    if not all(m['aligned'] for m in models):
        raise ValueError('Comparison requires two aligned RVGS v3 models')
    candidate = Recording(args.candidate, allow_aligned=True)
    if (not np.array_equal(reference.layers, candidate.layers)
            or not np.array_equal(reference.poses[:, :, 3:].any(2), candidate.poses[:, :, 3:].any(2))):
        raise ValueError('Different actor metadata or visibility')
    del candidate
    trajectories = [m['replay'].cpu().numpy() for m in models]
    environments = [Environment(path, times, args.holdout) for path in
                    (args.reference_env, args.candidate_env)]
    args.out.mkdir(exist_ok=False, parents=True)
    report = dict(holdout=args.holdout, resolution=[800, 450])
    for held in ([True, False] if args.train else [True]):
        scores = [Scores(), Scores()]
        for item in views(args.scene, reference, args.holdout, held=held):
            grid = ray_grid(gpu(item.k), gpu(item.view), 800, 450)
            preview = [item.rgb]
            for model, poses, env, score in zip(models, trajectories, environments, scores):
                table = exposure_pose(times, poses, item.frame, item.stamp)
                current = frame_model(dict(model, replay=gpu(table)[None]), 0)
                rgb, z, alpha = render(current, item.k, item.view, 800, 450)
                bg = env.sample(item.frame, grid)
                result = score.add(item, rgb.cpu().numpy(), alpha.cpu().numpy(),
                                   z.cpu().numpy(), bg.cpu().numpy())
                if held and item.frame == args.preview:
                    preview.append(np.rint(result*255).astype('uint8'))
            if len(preview) == 3:
                dest = args.out/f'{item.frame:06d}-{item.camera}.png'
                if not cv2.imwrite(str(dest), np.vstack(preview)[:, :, ::-1]):
                    raise OSError(dest)
        key = 'held' if held else 'training'
        report[key] = dict(reference=scores[0].report(), candidate=scores[1].report())
        print(key, report[key], flush=True)
        (args.out/'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scene', 'reference', 'reference_env', 'candidate', 'candidate_env', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--holdout', type=int, default=10)
    parser.add_argument('--preview', type=int, default=79)
    parser.add_argument('--train', action='store_true', help='Also score all training exposures')
    compare(parser.parse_args())
