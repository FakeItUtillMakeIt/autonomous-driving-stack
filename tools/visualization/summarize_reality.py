"""Summarize V4/V5/V6 run directories or logs from replay_reality.py.

SurfaceResolve counts are per displayed frame, including interpolated views.
The starting missing count is after current and selected historical surfaces
are merged, before forward reprojection from the previous display. Bracketed
pixels use inferred depth. Sky is a color-only subset of remaining holes.
Disocclusion.missing in older logs precedes color-only reconstruction.
"""
import argparse
import json
from pathlib import Path
import re
import statistics


def summarize(text):
    def rows(tag):
        return [dict(re.findall(r'(\w+)=([\d.]+)', line))
                for line in re.findall(r'\['+tag+r'\] ([^\n]+)', text)]

    if '[error]' in text:
        raise ValueError('The replay logged an error')
    heads = rows('GaussianHead')
    inputs = [int(row['frame']) for row in heads]
    if not inputs or len(set(inputs)) != len(inputs):
        raise ValueError('Expected a single replay with distinct GaussianHead frame IDs')
    result = {'inputs': len(inputs)}
    display = [r for r in rows('FreeView') if 'maps' in r]
    timing = rows('ReplayLatency')
    if timing or display:
        if len(display) != 1:
            raise ValueError('Expected a completed paced replay')
        dt = [float(r['total_ms']) for r in timing]
        ids = {int(r['frame']) for r in timing}
        r = display[0]
        result['display'] = dict(
            maps=int(r['maps']), map_hz=float(r['map_hz']), fps=float(r['render_hz']),
            rendered=int(r['rendered']), interpolated=int(r['interpolated']), missed=int(r['missed']),
            first_writes=len(ids), unobserved_inputs=len(set(inputs)-ids),
            mean_ms=statistics.mean(dt) if dt else None,
            p95_ms=statistics.quantiles(dt,n=100,method='inclusive')[94] if len(dt)>1 else next(iter(dt),None))
    online = rows('OnlineRadiance')
    if online:
        if [int(row['frame']) for row in online] != inputs:
            raise ValueError('OnlineRadiance rows do not match decoder inputs')
        n = sum(int(row['matched']) for row in online)
        before = sum(float(row['base_l1']) for row in online)
        after = sum(float(row['online_l1']) for row in online)
        # Score each issued prediction against the next observation, before
        # training on that target. Weight by matches, not by number of frames.
        result['radiance'] = dict(
            matched=n, predictions_before_budget=sum(int(row['adapted']) for row in online),
            base_rgb_mae=before/n if n else None, online_rgb_mae=after/n if n else None,
            change_pct=100*(after/before-1) if n and before else None)
    # Input-level tallies. A retained memory size and a process-wide CUDA
    # completion counter are gauges, not independent per-input increments.
    for tag, keys in [('VehicleFit', ('fitted',)), ('AtlasFit', ('corrected', 'evicted')),
                      ('DepthFusion', ('live', 'temporal', 'filled', 'overlap', 'rejected')),
                      ('AnchorSurface', ('supported',)), ('Stereo', ('matches',)),
                      ('JointHead', ('depth_pairs', 'tightened', 'anchors')),
                      ('SceneMemory', ('fused', 'restored'))]:
        data = rows(tag)
        if not data:
            continue
        if tag in ('JointHead', 'SceneMemory') and [int(r['frame']) for r in data] != inputs:
            raise ValueError(f'{tag} rows do not match decoder inputs')
        result[tag] = dict(samples=len(data), **{
            k: sum(int(r[k]) for r in data) for k in keys if all(k in r for r in data)})
        if tag == 'SceneMemory':
            retained = [int(r['retained']) for r in data]
            result[tag].update(retained_final=retained[-1], retained_peak=max(retained),
                               retained_mean=statistics.mean(retained))
    observed = rows('ObservedDepth')
    if observed:
        if [int(r['frame']) for r in observed] != inputs:
            raise ValueError('ObservedDepth rows do not match decoder inputs')
        grids = [int(r['cuda_grids']) for r in observed]
        if any(b < a for a, b in zip(grids, grids[1:])):
            raise ValueError('ObservedDepth CUDA counter went backwards')
        result['ObservedDepth'] = dict(samples=len(grids), cuda_grids=grids[-1])

    # A single input can be displayed several times. Always normalize by the
    # number of render observations and form each per-frame sum *before*
    # taking its median. Do not subtract sky or verified color substitutions.
    for tag, keys in [('Disocclusion', ('missing', 'verified', 'paired', 'extended')),
                      ('SurfaceResolve', ('missing', 'reprojected', 'bracketed', 'sky'))]:
        data = rows(tag)
        if not data:
            continue
        counts = {k: [int(r[k]) for r in data] for k in keys if all(k in r for r in data)}
        if tag == 'SurfaceResolve':
            if not {'missing', 'bracketed', 'reprojected'} <= counts.keys():
                raise ValueError('Incomplete SurfaceResolve counts')
            if any(sky > missing for sky, missing in zip(counts.get('sky', []), counts['missing'])):
                raise ValueError('Sky must be a subset of unresolved depth pixels')
            counts['missing_after_interpolation'] = counts['missing']
            after = [m+b for m, b in zip(counts['missing'], counts['bracketed'])]
            counts['missing_after_reprojection'] = after
            counts['missing_before_reprojection'] = [a+r for a, r in zip(after, counts['reprojected'])]
        result[tag] = dict(samples=len(data), **{k: sum(v) for k, v in counts.items()})
        result[tag]['per_render_mean'] = {k: statistics.mean(v) for k, v in counts.items()}
        result[tag]['per_render_median'] = {k: statistics.median(v) for k, v in counts.items()}
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', type=Path)
    args = parser.parse_args()
    report = {}
    for path in args.runs:
        log = path/'run.log' if path.is_dir() else path
        report[str(path)] = summarize(log.read_text(errors='replace'))
    print(json.dumps(report, indent=2, allow_nan=False))
