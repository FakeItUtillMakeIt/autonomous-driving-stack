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
    parser.add_argument('reference', type=Path, help='V7.1 views, or V7.2 paired directory with --refine')
    parser.add_argument('model', type=Path, help='RVGS export of the reference model')
    parser.add_argument('out', type=Path)
    parser.add_argument('--background', choices=('distant', 'online', 'black'), default='distant')
    parser.add_argument('--refine', action='store_true', help='Compare V7.3 against V7.2 using the same RVGS')
    args = parser.parse_args()
    if args.refine and args.background != 'distant':
        parser.error('--refine requires the distant background')
    count = len(json.loads((args.scene/'cameras.json').read_text())['frames'])
    args.out.mkdir(parents=True, exist_ok=False)
    videos = []
    for name, angle in [('follow', 180), ('side', 110)]:
        old = args.reference/(name if args.refine else f'{name}-fused')
        ref = old/'cameras' if args.refine else args.reference/f'{name}-layers'
        config = json.loads((old/'run.json').read_text())
        lens = next(node['params'] for node in config['nodes'] if node['id'] == 'map_vis')
        if args.refine:
            if (Path(lens['view3d_gaussian_scene']).resolve() != args.model.resolve() or
                    lens.get('view3d_gaussian_background', 'distant') != 'distant' or
                    lens.get('view3d_gaussian_refine') or
                    Path(lens['view3d_camera_dump']).resolve() != ref.resolve()):
                raise ValueError('Expected unrefined V7.2 views with the same model and camera dumps')
        elif Path(lens['view3d_neural_layers']).resolve() != ref.resolve():
            raise ValueError('Reference camera metadata and replay must match')
        new = args.out/name
        run(VIEW/'replay_reality.py', args.scene, '--fast', '--native', '--matched', '--capture-clock',
            '--azimuth', str(angle), '--dump-cameras', '--out', new, '--gaussian-scene', args.model,
            '--gaussian-background', args.background, *(['--gaussian-refine'] if args.refine else []))
        check_cameras(new/'cameras', ref, count)
        videos.extend((old/'view.mp4', new/'view.mp4'))
    labels = ('V7.2   Native 3DGS', 'V7.3   Refined') if args.refine else ('V7.1   Hybrid', 'V7.2   Native 3DGS')
    montage(videos, args.out/'comparison.mp4', count, labels=labels)
    for name, left, right in [('follow', *videos[:2]), ('side', *videos[2:])]:
        run(VIEW/'compare_reality.py', left, right, args.out/f'{name}.json', '--frames', str(count))


if __name__ == '__main__':
    main()
