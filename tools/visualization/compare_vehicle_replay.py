#!/usr/bin/env python3
"""Compare nearby vehicle regions of paired 720p follow-camera exports on CPU.

Inputs are a replay scene and two --matched --dump-cameras directories.
Writes a JSON report and adjacent PNG of unscaled, paired crops.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.reconstruction.benchmark import check_cameras
from tools.reconstruction.layers import load_layers
from tools.visualization.compare_reality import H, W, X, Y, h, summarize, w
from tools.visualization.project_detections_to_image import box_3d_corners


def regions(camera, boxes, layers, distance):
    """Project in the same screen convention as native_scene.cu. Drop box overlaps."""
    axes = np.reshape(camera['axes'], (3, 3))
    owner = np.zeros((H, W), np.int32)
    areas = {}
    for box in boxes:
        actor = box[0]+1
        points = box_3d_corners(*box[1:])-camera['eye']
        q = points @ axes.T
        if q[:, 2].min() <= .4:
            continue
        uv = (W/2, H/2) + camera['focal']*q[:, :2]/q[:, 2:] * [1, -1]
        hull = cv2.convexHull(np.floor(uv).astype(np.int32))
        x, y, dx, dy = cv2.boundingRect(hull)
        if x >= W or y >= H or x+dx <= 0 or y+dy <= 0:
            continue
        x0, y0 = max(0, x), max(0, y)
        tile = owner[y0:y+dy, x0:x+dx]
        inside = cv2.fillConvexPoly(np.zeros(tile.shape, np.uint8), hull-np.int32((x0, y0)), 1) != 0
        tile[inside] = np.where(tile[inside] == 0, actor, -1)
        if layers[actor] == 1 and np.linalg.norm(points.mean(0)) <= distance:
            areas[actor] = cv2.contourArea(hull)
    # Exclude the fixed chase-camera ego asset. Erode by three source pixels.
    owner[int(.46*H):, int(.36*W):int(.64*W)] = 0
    owner[owner < 0] = 0
    eroded = cv2.erode(owner.astype(np.float32), np.ones((7, 7), np.uint8))
    owner[eroded != owner] = 0
    sizes = np.bincount(owner.ravel(), minlength=len(layers))
    keep = {actor: int(sizes[actor]) for actor, area in areas.items()
            if sizes[actor] >= max(1500, .5*area)}
    eligible = np.zeros(len(layers), bool)
    eligible[list(keep)] = True
    owner[~eligible[owner]] = 0
    return owner, keep


def temporal(a, b, before, after):
    """As in compare_reality, additionally requiring a forward match to the same actor."""
    opts = (None, .5, 3, 15, 3, 5, 1.2, 0)
    fwd = cv2.calcOpticalFlowFarneback(a, b, *opts)
    bwd = cv2.calcOpticalFlowFarneback(b, a, *opts)
    x, y = X+fwd[..., 0], Y+fwd[..., 1]
    mapped = cv2.remap(after, x, y, cv2.INTER_NEAREST)
    residual = fwd+cv2.remap(bwd, x, y, cv2.INTER_LINEAR)
    valid = (before > 0) & (before == mapped) & (np.square(residual).sum(2) <= 1.)
    error = np.abs(cv2.remap(b.astype(np.float32), x, y, cv2.INTER_LINEAR)-a)
    return valid, error


def crops(best, frame, images, owner, sizes):
    # Exemplar selection depends only on the geometry, never on image differences.
    for actor, count in sizes.items():
        if actor in best and count <= best[actor][0]:
            continue
        x, y, dx, dy = cv2.boundingRect((owner == actor).astype('uint8'))
        if min(x, y, W-x-dx, H-y-dy) < 4:
            continue
        roi = np.s_[max(0, y-16):y+dy+16, max(0, x-16):x+dx+16]
        best[actor] = (count, frame, [image[roi].copy() for image in images])


def contact_sheet(best, labels):
    keys = sorted(best, key=lambda a: -best[a][0])[:4]
    if not keys:
        raise ValueError('No unclipped vehicle crops')
    width = max(260, max(best[a][2][0].shape[1] for a in keys))+12
    strips = []
    examples = []
    for actor in keys:
        pixels, frame, images = best[actor]
        height, size = images[0].shape[:2]
        strip = np.full((height+40, width*2, 3), 25, np.uint8)
        for j, (image, label) in enumerate(zip(images, labels)):
            x = j*width+(width-size)//2
            strip[34:34+height, x:x+size] = image
            cv2.putText(strip, f'{label}   /   {frame}   /   ID {actor}', (6+j*width, 23),
                        cv2.FONT_HERSHEY_SIMPLEX, .54, (240, 240, 240), 1, cv2.LINE_AA)
        strips.append(strip)
        examples.append(dict(actor=actor, frame=frame, pixels=pixels))
    return np.vstack(strips), examples


def compare(scene, folders, labels, distance):
    capture = json.loads((scene/'cameras.json').read_text())
    boxes = json.loads((scene/'offline_boxes.json').read_text())
    frames = capture['frames']
    if len(boxes) != len(frames) or len(frames) < 2:
        raise ValueError('Expected a box list per frame')
    tracks = 2+max((b[0] for group in boxes for b in group), default=-1)
    layers = load_layers(scene, capture, boxes, tracks)
    cameras = [d/'cameras' for d in folders]
    check_cameras(*cameras, len(frames))
    if len(list(cameras[1].glob('*.json'))) != len(frames):
        raise ValueError('Unexpected extra camera files')
    readers = [cv2.VideoCapture(str(d/'view.mp4'), cv2.CAP_FFMPEG,
               [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE]) for d in folders]
    sobel, flow, differences, coverage = [[], []], [[], []], [], []
    best, tracks_seen = {}, set()
    previous = None
    try:
        if any(not r.isOpened() or abs(r.get(cv2.CAP_PROP_FPS)-10) > .01 for r in readers):
            raise ValueError('Expected matched 10 FPS videos')
        for i, frame in enumerate(frames):
            camera = json.loads((cameras[0]/f'{i}.json').read_text())
            if (camera['frame'] != i or frame['frame_id'] != i or camera['width'] != W or camera['height'] != H
                    or camera['timestamp_ns'] != frame['lidar_timestamp']*1000):
                raise ValueError(f'Unmatched camera or timestamp at frame {i}')
            images = [r.read()[1] for r in readers]
            if any(bgr is None or bgr.shape != (H, W, 3) for bgr in images):
                raise ValueError(f'Expected paired 1280x720 frames at {i}')
            owner, sizes = regions(camera, boxes[i], layers, distance)
            if not sizes:
                previous = None
                continue
            tracks_seen.update(sizes)
            crops(best, i, images, owner, sizes)
            mask = owner > 0
            differences.append(float(cv2.absdiff(*images)[mask].mean()))
            small = owner[2::4, 2::4].astype(np.float32)
            current = []
            for j, bgr in enumerate(images):
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                dx, dy = (cv2.Sobel(gray, cv2.CV_32F, k, 1-k, scale=1/8) for k in (0, 1))
                sobel[j].append(float(cv2.magnitude(dx, dy)[mask].mean()))
                current.append(cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA))
            if previous is not None:
                old, ids = previous
                pairs = [temporal(a, b, ids, small) for a, b in zip(old, current)]
                common = pairs[0][0] & pairs[1][0]
                if common.any():
                    coverage.append(100*int(common.sum())/np.count_nonzero(ids))
                    for j, (_, error) in enumerate(pairs):
                        flow[j].append(float(error[common].mean()))
            previous = current, small
        if any(r.read()[0] for r in readers):
            raise ValueError('Videos longer than camera sequence')
    finally:
        for reader in readers:
            reader.release()
    if not coverage:
        raise ValueError('No common temporal samples for nearby vehicles')
    sheet, examples = contact_sheet(best, labels)
    report = dict(frames=len(frames), scored_frames=len(differences), pairs=len(coverage),
                  actors=sorted(tracks_seen), max_distance_m=distance, examples=examples,
                  rgb_mae=summarize(differences), flow_coverage_pct=summarize(coverage),
                  definitions={
                      'roi': 'Projected vehicle box hulls, excluding overlaps and fixed ego area. Three pixels eroded. At least 1500 pixels and half the original area retained.',
                      'rgb_mae': 'Absolute difference between renders over all RGB channels, 0-255.',
                      'sobel': 'Native grayscale 3x3 Sobel magnitude divided by 8. Noise and seams can increase it.',
                      'flow_mae': 'Grayscale MAE at 320x180 after independent Farneback warps. Common same-actor pixels with roundtrip error <=1 reduced pixel. Blur may decrease it.',
                      'limitations': 'Equal weight per eligible frame or pair. Projected boxes can include background and occluders. No photographic ground truth. Assumes ordered matched chase views.'})
    for j, key in enumerate(('reference', 'new')):
        report[key] = dict(label=labels[j], sobel=summarize(sobel[j]), flow_mae=summarize(flow[j]))
    report['mean_change_pct'] = {}
    for key in ('sobel', 'flow_mae'):
        base = report['reference'][key]['mean']
        report['mean_change_pct'][key] = 100*(report['new'][key]['mean']/base-1) if base else None
    return report, sheet


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('new', type=Path)
    parser.add_argument('output', type=Path, help='New .json path, also writes a sibling .png')
    parser.add_argument('--labels', nargs=2, default=('Reference', 'Candidate'))
    parser.add_argument('--distance', type=float, default=25.)
    args = parser.parse_args()
    png = args.output.with_suffix('.png')
    if not 0 < args.distance <= 65 or args.output.suffix != '.json' or args.output.exists() or png.exists():
        parser.error('Choose an unused .json path and distance in (0, 65]')
    report, image = compare(args.scene, (args.reference, args.new), args.labels, args.distance)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if not cv2.imwrite(str(png), image):
        raise OSError(png)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(report['scored_frames'], 'frames,', report['pairs'], 'pairs', report['mean_change_pct'])
