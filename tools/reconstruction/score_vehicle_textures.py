"""Evaluate native vehicle texturing against held camera exposures at 800x450."""
import argparse
import ctypes as c
import json
import os
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np

if __package__:
    from .refine_actors import Recording, observations
else:
    from refine_actors import Recording, observations


def load_pair(build, model, atlas, *, surfaces=False, reference=None, reference_atlas=None):
    source = Path(__file__).resolve().with_suffix('.cpp')
    root = source.parents[2]
    build = build.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        bridge = Path(tmp)/'renderer.so'
        subprocess.run([os.environ.get('CXX', 'c++'), '-O2', '-shared', '-fPIC', '-std=c++17',
                        '-I', root/'src', '-I', root/'include', source, build/'liblidar_nodes.so',
                        f'-Wl,-rpath,{build}', '-o', bridge], check=True)
        lib = c.CDLL(str(bridge))
    lib.load_pair.argtypes = [c.c_char_p, c.c_char_p, c.c_char_p, c.c_int, c.c_char_p]
    lib.render_pair.argtypes = [c.c_int, c.c_int, c.c_float, c.c_void_p, c.c_void_p,
                                c.c_int, c.c_uint64, c.c_int64, c.c_void_p]
    if lib.load_pair(bytes(reference or model), bytes(model), bytes(atlas), surfaces,
                     bytes(reference_atlas) if reference_atlas else None):
        raise RuntimeError('Native model load failed')
    return lib


def render(lib, k, view, frame, stamp, offset, pixels):
    # FreeView uses a centered principal point and square pixels. Render overscan,
    # then sample both images at the identical calibrated pixel centers.
    w, h = 960, 640
    eye = np.ascontiguousarray(-view[:3, :3].T @ view[:3, 3], dtype=np.float32)
    axes = np.ascontiguousarray(np.diag([1, -1, 1]) @ view[:3, :3], dtype=np.float32)
    uv = (pixels @ np.linalg.inv(k).T)[..., :2]*k[0, 0]+[w/2-.5, h/2-.5]
    if not ((uv >= 0) & (uv < [w-1, h-1])).all():
        raise ValueError('Calibrated view exceeds the native overscan')
    pair = np.empty((2, h, w, 3), np.uint8)
    if lib.render_pair(w, h, k[0, 0], eye.ctypes.data, axes.ctypes.data, frame, stamp, offset, pair.ctypes.data):
        raise RuntimeError(f'Native render failed at frame {frame}')
    grid = uv.astype(np.float32)
    return np.stack([cv2.remap(image, grid, None, cv2.INTER_LINEAR) for image in pair])


def scores(rows, labels):
    return {label: dict(points=int(n), psnr_db=-10*np.log10(max(error/n, 1.e-12)), edges=int(edges),
                        edge_psnr_db=-10*np.log10(max(edge_error/edges, 1.e-12)) if edges else None)
            for label, (n, error, edges, edge_error) in zip(labels, rows)}


def preview(path, best, names):
    actors = sorted(best, key=lambda a: -best[a][0])[:4]
    width = max(230, max(best[a][2][0].shape[1] for a in actors))
    strips = []
    for actor in actors:
        _, frame, patches = best[actor]
        h, w = patches[0].shape[:2]
        strip = np.full((h+32, width*3, 3), 25, np.uint8)
        labels = (f'Camera / frame {frame} / ID {actor}', *names)
        for i, (image, label) in enumerate(zip(patches, labels)):
            col = width*i+(width-w)//2
            strip[32:, col:col+w] = image
            cv2.putText(strip, label, (col+5, 22), cv2.FONT_HERSHEY_SIMPLEX, .55, (234, 234, 234), 1, cv2.LINE_AA)
        strips.append(strip)
    if not cv2.imwrite(str(path), np.vstack(strips)):
        raise OSError(path)


def evaluate(lib, times, test, labels):
    y, x = np.mgrid[:450, :800]
    pixels = np.stack([x+.5, y+.5, np.ones_like(x)], 2)
    total = np.zeros((2, 4), np.float64)
    best, per_actor = {}, {}
    previous = None
    changed = maxgap = exposures = 0
    for frame, actor, path, k, view, x, y, _, _, timestamp in test:
        # observations() groups all visible vehicles of one exposure consecutively.
        key = frame, path, timestamp
        if key != previous:
            previous = key
            exposures += 1
            stamp = int(times[frame])
            offset = int(timestamp)*1000-stamp
            maxgap = max(maxgap, abs(offset))
            pair = render(lib, k, view, frame, stamp, offset, pixels)
            photo = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_2)
            if photo is None or photo.shape != (450, 800, 3):
                raise ValueError(path)
            gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
            dx, dy = (cv2.Sobel(gray, cv2.CV_32F, a, 1-a, scale=1/8) for a in (0, 1))
            mask = cv2.magnitude(dx, dy) >= 12
        edge = mask[y, x]
        sq = np.square((pair[:, y, x].astype(np.float64)-photo[y, x])/255).mean(2)
        changed += int(np.any(pair[0, y, x] != pair[1, y, x], 1).sum())
        result = np.column_stack([np.full(2, len(x)), sq.sum(1), np.full(2, edge.sum()), sq[:, edge].sum(1)])
        total += result
        per_actor.setdefault(actor, np.zeros_like(total))[:] += result
        if actor not in best or len(x) > best[actor][0]:
            roi = np.s_[max(0, y.min()-18):y.max()+19, max(0, x.min()-18):x.max()+19]
            best[actor] = len(x), frame, [image[roi].copy() for image in (photo, *pair)]
    report = dict(max_abs_offset_ns=maxgap, held_views=len(test), unique_photos=exposures, changed_hits=changed,
                  per_actor={str(a): scores(r, labels) for a, r in per_actor.items()}, **scores(total, labels))
    return report, best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scene', 'model', 'atlas', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--holdout', type=int, default=10)
    parser.add_argument('--build', type=Path, default=Path('build'))
    parser.add_argument('--reference-atlas', type=Path, help='Compare against an earlier vehicle atlas')
    args = parser.parse_args()
    if args.holdout < 2 or args.out.exists():
        parser.error('Choose a new output directory and a holdout interval >=2')
    cv2.setNumThreads(1)
    model = Recording(args.model)
    model.check_holdout(args.holdout)
    for atlas in filter(None, (args.atlas, args.reference_atlas)):
        metrics = atlas.parent/'metrics.json'
        if metrics.exists() and json.loads(metrics.read_text()).get('holdout', args.holdout) != args.holdout:
            parser.error('Atlas and evaluation split differ')
    with args.atlas.open('rb') as source:
        panels = source.read(8) == b'RVVT0002'
    labels = ('V9.6' if args.reference_atlas else 'V9.5', 'V9.7' if panels else 'V9.6')
    if labels[0] == labels[1]:
        labels = ('Reference', 'Candidate')
    _, test = observations(args.scene, model, args.holdout, layered=True)
    lib = load_pair(args.build, args.model, args.atlas, reference_atlas=args.reference_atlas)
    report, best = evaluate(lib, model.times, test, labels)
    if args.reference_atlas:
        report['reference_atlas'] = str(args.reference_atlas)
    report.update(model=str(args.model), atlas=str(args.atlas), holdout=args.holdout)
    args.out.mkdir(parents=True)
    preview(args.out/'comparison.png', best, labels)
    (args.out/'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print({k: v for k, v in report.items() if k != 'per_actor'})


if __name__ == '__main__':
    main()
