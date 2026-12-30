"""Compare native RVGS with matched hybrid views, or refined RVGS with native views."""
import argparse
import json
from pathlib import Path

if __package__:
    from .benchmark import VIEW, check_cameras, run
    from .compare_replays import montage
else:
    from benchmark import VIEW, check_cameras, run
    from compare_replays import montage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', type=Path)
    parser.add_argument('reference', type=Path, help='Matched reference views (V7.3 or later for --quality)')
    parser.add_argument('model', type=Path, help='Candidate RVGS file')
    parser.add_argument('out', type=Path)
    parser.add_argument('--background', choices=('distant', 'online', 'black'), default='distant')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--quality', type=int, choices=range(74, 80), help='Compare against an earlier refinement stage')
    mode.add_argument('--refine', action='store_true', help='Compare V7.3 against V7.2 using the same RVGS')
    mode.add_argument('--static-refit', action='store_true', help='Compare V8.0 and V7.9 at quality 79')
    args = parser.parse_args()
    native = args.refine or args.static_refit or args.quality is not None
    if native and args.background != 'distant':
        parser.error('Refinement requires the distant background')
    baseline = None
    if args.static_refit:
        baseline = 79
        flags = ['--gaussian-quality', '79']
        labels = ('V7.9', 'V8.0')
    elif args.quality:
        flags = ['--gaussian-quality', str(args.quality)]
    elif args.refine:
        baseline = 72
        flags = ['--gaussian-refine']
        labels = ('V7.2   Native 3DGS', 'V7.3   Refined')
    else:
        flags = []
        labels = ('V7.1   Hybrid', 'V7.2   Native 3DGS')
    count = len(json.loads((args.scene/'cameras.json').read_text())['frames'])
    args.out.mkdir(parents=True, exist_ok=False)
    videos = []
    for name, angle in [('follow', 180), ('side', 110)]:
        old = args.reference/(name if native else f'{name}-fused')
        ref = old/'cameras' if native else args.reference/f'{name}-layers'
        config = json.loads((old/'run.json').read_text())
        lens = next(node['params'] for node in config['nodes'] if node['id'] == 'map_vis')
        if native:
            reference_quality = lens.get('view3d_gaussian_quality', 73 if lens.get('view3d_gaussian_refine') else 72)
            if args.quality:
                if baseline is None:
                    baseline = reference_quality
                if not 73 <= baseline < args.quality:
                    raise ValueError('Expected an earlier quality stage as the reference')
                labels = (f'V7.{baseline-70}', f'V7.{args.quality-70}')
            if ((args.refine and Path(lens['view3d_gaussian_scene']).resolve() != args.model.resolve()) or
                    lens.get('view3d_gaussian_background', 'distant') != 'distant' or
                    reference_quality != baseline or
                    (args.static_refit and not lens.get('view3d_taa', True)) or
                    Path(lens['view3d_camera_dump']).resolve() != ref.resolve()):
                raise ValueError('Wrong native reference stage, model, background or camera dump path')
        elif Path(lens['view3d_neural_layers']).resolve() != ref.resolve():
            raise ValueError('Reference camera metadata and replay must match')
        new = args.out/name
        run(VIEW/'replay_reality.py', args.scene, '--fast', '--native', '--matched', '--capture-clock',
            '--azimuth', str(angle), '--dump-cameras', '--out', new, '--gaussian-scene', args.model,
            '--gaussian-background', args.background, *flags)
        check_cameras(new/'cameras', ref, count)
        videos.extend((old/'view.mp4', new/'view.mp4'))
    montage(videos, args.out/'comparison.mp4', count, labels=labels)
    for name, left, right in [('follow', *videos[:2]), ('side', *videos[2:])]:
        run(VIEW/'compare_reality.py', left, right, args.out/f'{name}.json', '--frames', str(count))


if __name__ == '__main__':
    main()
