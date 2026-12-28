"""Compare the native RVGS renderer with a matched V7.1 hybrid replay."""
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
    parser.add_argument('reference', type=Path, help='V7.1 views directory')
    parser.add_argument('model', type=Path, help='RVGS export of the reference model')
    parser.add_argument('out', type=Path)
    parser.add_argument('--background', choices=('distant', 'online', 'black'), default='distant')
    args = parser.parse_args()
    count = len(json.loads((args.scene/'cameras.json').read_text())['frames'])
    args.out.mkdir(parents=True, exist_ok=False)
    videos = []
    for name, angle in [('follow', 180), ('side', 110)]:
        old = args.reference/f'{name}-fused'
        ref = args.reference/f'{name}-layers'
        config = json.loads((old/'run.json').read_text())
        lens = next(node['params'] for node in config['nodes'] if node['id'] == 'map_vis')
        if Path(lens['view3d_neural_layers']).resolve() != ref.resolve():
            raise ValueError('Reference camera metadata and replay must match')
        new = args.out/name
        run(VIEW/'replay_reality.py', args.scene, '--fast', '--native', '--matched', '--capture-clock',
            '--azimuth', str(angle), '--dump-cameras', '--out', new, '--gaussian-scene', args.model,
            '--gaussian-background', args.background)
        check_cameras(new/'cameras', ref, count)
        videos.extend((old/'view.mp4', new/'view.mp4'))
    montage(videos, args.out/'comparison.mp4', count, labels=('V7.1   Hybrid', 'V7.2   Native 3DGS'))
    for name, left, right in [('follow', *videos[:2]), ('side', *videos[2:])]:
        run(VIEW/'compare_reality.py', left, right, args.out/f'{name}.json', '--frames', str(count))


if __name__ == '__main__':
    main()
