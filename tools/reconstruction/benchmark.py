"""Reproduce V6 versus V7 on identical recorded viewpoints, with optional NuRec exports."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VIEW = ROOT/'tools/visualization'
SCENE = ROOT/'tools/reconstruction/scene.py'


def run(script, *args):
    subprocess.run([sys.executable, script, *args], check=True)


def check_cameras(actual, expected, count):
    if len(list(actual.glob('*.json'))) != count:
        raise ValueError(f'Incomplete camera sequence in {actual}')
    for i in range(count):
        name = f'{i}.json'
        if json.loads((actual/name).read_text()) != json.loads((expected/name).read_text()):
            raise ValueError(f'Mismatched camera, frame or timestamp at {actual/name}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--model', type=Path, help='Reuse a fitted checkpoint from this capture')
    parser.add_argument('--nurec', type=Path, help='External paired renders with camera metadata')
    parser.add_argument('--steps', type=int, default=3000)
    args = parser.parse_args()
    out = args.out
    count = len(json.loads((args.scene/'cameras.json').read_text())['frames'])
    out.mkdir(parents=True, exist_ok=False)
    run(VIEW/'validate_views.py', args.scene, out/'capture.json')
    if not args.model:
        run(SCENE, 'fit', args.scene, out/'fit', '--steps', str(args.steps))
    model = args.model or out/'fit/scene.pt'
    for name, angle in [('follow', 180), ('side', 110)]:
        baseline = out/name
        layers = out/f'{name}-layers'
        hybrid = out/f'{name}-fused'
        replay = [VIEW/'replay_reality.py', args.scene, '--fast', '--native', '--matched',
                  '--capture-clock', '--azimuth', str(angle)]
        run(*replay, '--out', baseline, '--dump-cameras')
        run(SCENE, 'layers', model, baseline/'cameras', layers)
        run(*replay, '--out', hybrid, '--layers', layers)
        run(VIEW/'compare_reality.py', baseline/'view.mp4', hybrid/'view.mp4',
            out/f'{name}-fused.json', '--frames', str(count))
        if args.nurec:
            external = args.nurec/name
            check_cameras(external/'cameras', baseline/'cameras', count)
            for ref in (baseline, hybrid):
                run(VIEW/'compare_reality.py', ref/'view.mp4', external/'view.mp4',
                    out/f'{ref.name}-nurec.json', '--frames', str(count))


if __name__ == '__main__':
    main()
