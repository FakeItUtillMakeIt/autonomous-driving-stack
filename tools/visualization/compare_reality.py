#!/usr/bin/env python3
"""CPU-only, paired diagnostics for RealityView 720p --native --matched exports.

Run compare_reality.py reference.mp4 new.mp4 result.json. Use the same ordered inputs,
viewpoint and rendering options for both videos, without interpolation. Frame
count and rate are checked, but video frames carry no unique source IDs.

The reference is another rendering, not photographic ground truth. Warping
error can fall because of blur or missing geometry, and stronger gradients can
be caused by noise and seams. Neither metric establishes geometric accuracy.
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

W, H = 1280, 720
w, h = 320, 180
cv2.ocl.setUseOpenCL(False)
cv2.setNumThreads(1)

# Exclude borders and a generously padded fixed ego-car region in both frames.
Y, X = np.mgrid[:h, :w].astype(np.float32)
valid_roi = ((X >= 5) & (X < w-5) & (Y >= 5) & (Y < h-5) &
             ((Y < .40*h) | (X < .30*w) | (X >= .70*w)))
roi8 = valid_roi.astype(np.uint8)
# Native resolution roadside strips, excluding the car and central traffic.
sides = (np.s_[int(.17*H):int(.80*H), int(.04*W):int(.30*W)],
         np.s_[int(.17*H):int(.80*H), int(.70*W):int(.96*W)])


def prepare(bgr):
    if bgr.shape[:2] != (H, W):
        raise ValueError('Both sources must be native 1280x720 video')
    mono = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edge = []
    for area in sides:
        patch = mono[area]
        dx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3, scale=1/8)
        dy = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3, scale=1/8)
        edge.append(float(cv2.magnitude(dx, dy)[1:-1, 1:-1].mean()))
    return cv2.resize(mono, (w, h), interpolation=cv2.INTER_AREA), sum(edge)/2


def temporal(a, b):
    opt = (None, .5, 3, 15, 3, 5, 1.2, 0)
    fwd = cv2.calcOpticalFlowFarneback(a, b, *opt)
    bwd = cv2.calcOpticalFlowFarneback(b, a, *opt)
    x, y = X+fwd[:, :, 0], Y+fwd[:, :, 1]
    # Roundtrip consistency rejects unmatched regions/occlusions, to the
    # extent they can be identified from the render alone.
    back = cv2.remap(bwd, x, y, cv2.INTER_LINEAR)
    residual = fwd + back
    err2 = residual[:, :, 0]**2 + residual[:, :, 1]**2
    keep = valid_roi & (cv2.remap(roi8, x, y, cv2.INTER_NEAREST) != 0) & (err2 <= 1.)
    warped = cv2.remap(b.astype(np.float32), x, y, cv2.INTER_LINEAR)
    return keep, np.abs(warped-a)


def summarize(values):
    v = np.asarray(values, dtype=np.float64)
    return {'mean': float(v.mean()), 'median': float(np.median(v)),
            'p95': float(np.percentile(v, 95))}


def compare(paths, n):
    readers = [cv2.VideoCapture(str(p), cv2.CAP_FFMPEG,
               [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE]) for p in paths]
    names = ['reference', 'new']
    samples = [dict(side_sobel=[], flow_mae=[], flow_coverage_pct=[]) for _ in paths]
    common_coverage = []
    try:
        for r, p in zip(readers, paths):
            if not r.isOpened() or not math.isclose(r.get(cv2.CAP_PROP_FPS), 10., abs_tol=.01):
                raise ValueError(f'Cannot open as matched 10 FPS video: {p}')
        prev = None
        for i in range(n):
            current = []
            for j, r in enumerate(readers):
                ok, frame = r.read()
                if not ok:
                    raise RuntimeError(f'{names[j]} ended early at frame {i}')
                gray, edge = prepare(frame)
                samples[j]['side_sobel'].append(edge)
                current.append(gray)
            if prev is not None:
                results = [temporal(p, c) for p, c in zip(prev, current)]
                common = results[0][0] & results[1][0]
                if not common.any():
                    raise ValueError(f'No common temporal support for pair {i-1}-{i}')
                common_coverage.append(100*int(common.sum())/int(valid_roi.sum()))
                for j, (mask, error) in enumerate(results):
                    samples[j]['flow_coverage_pct'].append(100*int(mask.sum())/int(valid_roi.sum()))
                    samples[j]['flow_mae'].append(float(error[common].mean()))
            prev = current
        if any(r.read()[0] for r in readers):
            raise ValueError(f'Expected exactly {n} frames, found more')
    finally:
        for r in readers:
            r.release()
    report = {
        'frames': n, 'pairs': n-1, 'fps': 10, 'source_size': [W,H],
        'opencv': cv2.__version__, 'common_coverage_pct': summarize(common_coverage),
        'definitions': {
            'flow_mae': 'Mean absolute grayscale error (0-255) after separate 320x180 forward Farneback warps on a shared mask. Lower can indicate less flicker, or blur.',
            'flow_coverage_pct': 'Percent of eligible source pixels retained. Mask excludes a 5px border and central x=[30%,70%) below y=40% in both frames. Roundtrip error <=1 reduced pixel.',
            'common_coverage_pct': 'Intersection of both valid flow masks as percent of the same source ROI. Coverage is not geometry completeness.',
            'side_sobel': 'Native-resolution mean 3x3 Sobel gradient magnitude /8, grayscale units per pixel. Roadside x=4-30%,70-96%, y=17-80%. Stronger edges can include noise or seams.',
            'summary': 'Statistics over equally weighted frame or pair means. Percent change = 100*(new-reference)/reference for means.',
            'limitations': 'No real-camera ground truth. Roadside ROI approximates static background and may contain traffic. Parallax, lighting, flow errors, compression, mask and detail changes can affect all scores. Matching pose and frame order are assumed.',
        }
    }
    for name, series in zip(names, samples):
        report[name] = {key: summarize(v) for key, v in series.items()}
    change = report['mean_change_pct'] = {}
    for key in samples[0]:
        base = report['reference'][key]['mean']
        change[key] = 100*(report['new'][key]['mean']/base-1) if base else None
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('new', type=Path)
    parser.add_argument('result', type=Path)
    parser.add_argument('--frames', type=int, default=196, help='Exact expected frame count')
    args = parser.parse_args()
    if args.frames < 2 or args.result.resolve() in (args.reference.resolve(), args.new.resolve()):
        parser.error('Require >=2 frames and a separate output path')
    report = compare((args.reference, args.new), args.frames)
    args.result.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    for name in ('reference','new','common_coverage_pct','mean_change_pct'):
        print(name, report[name])
