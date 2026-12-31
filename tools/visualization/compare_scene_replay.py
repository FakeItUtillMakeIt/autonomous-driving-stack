#!/usr/bin/env python3
"""Compare fixed areas of two matched 720p follow-camera replays on CPU.

Pass two --matched --dump-cameras output directories and a new JSON path.
The adjacent PNG shows native-resolution crops from the selected frame.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.reconstruction.benchmark import check_cameras
from tools.visualization.compare_reality import H, W, h, summarize, temporal, w

# Rectangles on the 320x180 flow grid, (left, top, width, height).
# The fixed follow camera places the ego asset inside the lower central gap.
REGIONS = {
    'sky': [(80, 5, 160, 28)],
    'roadside': [(16, 34, 80, 64), (224, 34, 80, 64)],
    'road': [(48, 100, 48, 70), (224, 100, 48, 70)],
}


def crop(image, rect, scale):
    x, y, dx, dy = rect
    return image[y*scale:(y+dy)*scale, x*scale:(x+dx)*scale]


def preview(images, labels, index):
    rows = []
    for name, boxes in REGIONS.items():
        width = W//2+4
        row = np.full((4*boxes[0][3]+36, 2*width+12, 3), 25, np.uint8)
        title = 'Upper scene' if name == 'sky' else name.title()
        for j, (image, label) in enumerate(zip(images, labels)):
            x = j*(width+12)+(width-4*sum(b[2] for b in boxes)-4*(len(boxes)-1))//2
            cv2.putText(row, f'{label}   /   {title}   /   Frame {index}', (x+6, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, .58, (240, 240, 240), 1, cv2.LINE_AA)
            for box in boxes:
                patch = crop(image, box, 4)
                row[36:, x:x+patch.shape[1]] = patch
                x += patch.shape[1]+4
        rows.append(row)
    return np.vstack(rows)


def compare(folders, labels=('Reference', 'Candidate'), frame=None):
    cameras = [folder/'cameras' for folder in folders]
    count = len(list(cameras[1].glob('*.json')))
    frame = count//2 if frame is None else frame
    if count < 2 or not 0 <= frame < count:
        raise ValueError('Require at least two camera dumps and an in-range preview frame')
    check_cameras(*cameras, count)
    masks = {}
    for name, boxes in REGIONS.items():
        mask = masks[name] = np.zeros((h, w), bool)
        for box in boxes:
            crop(mask, box, 1)[:] = True

    stats = {name: [dict(sobel=[], flow_mae=[]) for _ in folders] for name in masks}
    coverage = {name: [] for name in masks}
    readers = [cv2.VideoCapture(str(d/'view.mp4'), cv2.CAP_FFMPEG,
               [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE]) for d in folders]
    try:
        if any(not r.isOpened() or not math.isclose(r.get(cv2.CAP_PROP_FPS), 10., abs_tol=.01) for r in readers):
            raise ValueError('Expected two 10 FPS videos')
        previous, stamp = None, -1
        for i in range(count):
            camera = json.loads((cameras[0]/f'{i}.json').read_text())
            if (camera['frame'] != i or camera['timestamp_ns'] <= stamp or
                    (camera['width'], camera['height']) != (W, H)):
                raise ValueError(f'Invalid camera sequence at frame {i}')
            stamp = camera['timestamp_ns']
            images = [r.read()[1] for r in readers]
            if any(bgr is None or bgr.shape != (H, W, 3) for bgr in images):
                raise ValueError(f'Expected paired 1280x720 frames at {i}')
            if i == frame:
                sheet = preview(images, labels, i)
            current = []
            for j, image in enumerate(images):
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                dx, dy = (cv2.Sobel(gray, cv2.CV_32F, a, 1-a, scale=1/8) for a in (0, 1))
                magnitude = cv2.magnitude(dx, dy)
                for name, boxes in REGIONS.items():
                    stats[name][j]['sobel'].append(np.mean([crop(magnitude, b, 4).mean() for b in boxes]))
                current.append(cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA))
            if previous is not None:
                flows = [temporal(a, b) for a, b in zip(previous, current)]
                common = flows[0][0] & flows[1][0]
                for name, mask in masks.items():
                    keep = common & mask
                    coverage[name].append(100*keep.sum()/mask.sum())
                    if keep.any():
                        for j, (_, error) in enumerate(flows):
                            stats[name][j]['flow_mae'].append(error[keep].mean())
            previous = current
        if any(r.read()[0] for r in readers):
            raise ValueError('Video longer than camera sequence')
    finally:
        for reader in readers:
            reader.release()

    report = dict(frames=count, preview_frame=frame, labels=labels, regions={}, definitions={
        'boxes': 'Source rectangles [x,y,width,height] on a 320x180 grid. Multiply by four for native pixels.',
        'sobel': 'Mean native 3x3 grayscale Sobel magnitude /8. Noise and seams can increase it.',
        'flow_mae': 'Mean grayscale error after separate 320x180 Farneback warps on common valid pixels.',
        'coverage_pct': 'Percent of each region retained by both roundtrip checks. Pairs without support are skipped.',
        'limitations': 'Fixed screen regions for a follow camera can include buildings, traffic or shadows. '
                       'Blur can lower temporal error. Statistics weight frames or valid pairs equally.'})
    for name, series in stats.items():
        if not series[0]['flow_mae']:
            raise ValueError(f'No common flow support for {name}')
        region = report['regions'][name] = dict(boxes=REGIONS[name], pairs=len(series[0]['flow_mae']),
                                              coverage_pct=summarize(coverage[name]), mean_change_pct={})
        for key, sample in zip(('reference', 'new'), series):
            region[key] = {k: summarize(v) for k, v in sample.items()}
        for key in series[0]:
            base = region['reference'][key]['mean']
            region['mean_change_pct'][key] = 100*(region['new'][key]['mean']/base-1) if base else None
    return report, sheet


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('reference', 'new', 'output'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--frame', type=int, help='Zero-based preview frame, defaults to the middle frame')
    parser.add_argument('--labels', nargs=2, default=('Reference', 'Candidate'))
    args = parser.parse_args()
    png = args.output.with_suffix('.png')
    if args.output.suffix != '.json' or args.output.exists() or png.exists():
        parser.error('Use a new .json path with a free sibling .png path')
    report, sheet = compare((args.reference, args.new), args.labels, args.frame)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(png), sheet):
        raise OSError(png)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    for name, region in report['regions'].items():
        print(name, region['mean_change_pct'])
