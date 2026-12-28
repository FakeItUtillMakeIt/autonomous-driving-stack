"""Compare a V7.1 checkpoint with a V7 or V7.1 replay on the same cameras."""
import argparse
import json
import subprocess
from pathlib import Path

if __package__:
    from .benchmark import SCENE, VIEW, check_cameras, run
else:
    from benchmark import SCENE, VIEW, check_cameras, run


def montage(paths, dest, count, raw=False, labels=("V7", "V7.1")):
    # Alternate reference and candidate within each row. Composite straight alpha on black.
    command = ['ffmpeg', '-v', 'error', '-nostdin', '-n']
    for path in paths:
        if raw:
            command.extend(['-framerate', '10', '-start_number', '0'])
        command.extend(['-i', str(path)])
    filters = []
    for i in range(4):
        label = labels[i % 2] + ('  Follow' if i < 2 else '  Side')
        prefix = 'format=gbrap,premultiply=inplace=1,format=gbrp,' if raw else ''
        filters.append(f'[{i}:v]{prefix}scale=960:540,drawtext=text={label}:fontsize=21:'
                       f'x=16:y=16:fontcolor=white:box=1:boxcolor=black@0.7[v{i}]')
    filters += ['[v0][v1]hstack[top]', '[v2][v3]hstack[bottom]', '[top][bottom]vstack']
    command.extend(['-filter_complex_threads', '3', '-filter_complex', ';'.join(filters),
                    '-frames:v', str(count), '-c:v', 'libx264', '-threads', '4', '-preset', 'veryfast',
                    '-crf', '16', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(dest)])
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', type=Path)
    parser.add_argument('reference', type=Path, help='Reference directory with replay videos and layers')
    parser.add_argument('model', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--suffix', default='fused', help='Reference replay directory suffix')
    parser.add_argument('--resolution-comparison', type=Path, metavar='CAMERA_RUN',
                        help='Compare V7.1 mixed vs full resolution using original V7 camera dumps')
    parser.add_argument('--snapshot', type=int, default=0)
    args = parser.parse_args()
    frames = json.loads((args.scene/'cameras.json').read_text())['frames']
    count = len(frames)
    if not 0 <= args.snapshot < count:
        parser.error('Snapshot is outside the sequence')
    args.out.mkdir(parents=True, exist_ok=False)
    videos, raw = [], []
    camera_root = args.resolution_comparison or args.reference
    labels = ('V7.1   Mixed 800x450', 'V7.1   Full 1600x900') if args.resolution_comparison else ('V7', 'V7.1')
    for name, angle in [('follow', 180), ('side', 110)]:
        old = args.reference/f'{name}-{args.suffix}'
        baseline = args.reference/f'{name}-layers'
        cameras = camera_root/name/'cameras'
        check_cameras(baseline, cameras, count)
        config = json.loads((old/'run.json').read_text())
        lens = next(node['params'] for node in config['nodes'] if node['id'] == 'map_vis')
        if Path(lens['view3d_neural_layers']).resolve() != baseline.resolve():
            raise ValueError('Reference replay must use the matching reference layers')
        layers = args.out/f'{name}-layers'
        fused = args.out/f'{name}-fused'
        snapshot = ['--snapshot', str(args.snapshot)] if name == 'follow' else []
        run(SCENE, 'layers', args.model, cameras, layers, *snapshot)
        run(VIEW/'replay_reality.py', args.scene, '--fast', '--native', '--matched', '--capture-clock',
            '--azimuth', str(angle), '--out', fused, '--layers', layers)
        run(VIEW/'compare_reality.py', old/'view.mp4', fused/'view.mp4',
            args.out/f'{name}.json', '--frames', str(count))
        videos.extend([old/'view.mp4', fused/'view.mp4'])
        raw.extend([baseline/'%d.png', layers/'%d.png'])
    montage(videos, args.out/'comparison.mp4', count, labels=labels)
    montage(raw, args.out/'gaussians.mp4', count, raw=True, labels=labels)


if __name__ == '__main__':
    main()
