"""Pack a V7.1 checkpoint for the CUDA FreeView renderer (no libtorch at runtime)."""
import argparse
import struct
from pathlib import Path

import numpy as np
import torch


def export(model, output):
    p = torch.load(model, map_location='cpu', weights_only=True)
    n, frames, tracks = len(p['xyz']), len(p['timestamps_ns']), p['replay'].shape[1]
    coeffs = 1+p['sh'].shape[1]
    if coeffs not in (4, 9, 16) or not n or not tracks or not frames:
        raise ValueError('Unsupported scene dimensions')
    times = np.asarray(p['timestamps_ns'], dtype='<u8')
    if times.shape != (frames,) or (times[1:] <= times[:-1]).any():
        raise ValueError('Invalid timestamps')
    ids = p['ids']
    if ids.shape != (n,) or ids.dtype != torch.long or ids.min() < 0 or ids.max() >= tracks:
        raise ValueError('Invalid instance IDs')
    if p['replay'].shape != (frames, tracks, 5):
        raise ValueError('Expected translation and yaw for each instance')
    # Store local covariance as six symmetric entries. Only the yaw changes at replay.
    q = p['quat']
    if q.shape != (n, 4) or (q.norm(dim=1) < 1e-6).any():
        raise ValueError('Invalid rotation')
    w, x, y, z = torch.nn.functional.normalize(q).unbind(1)
    r = torch.stack((1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                     2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                     2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), 1).view(n, 3, 3)
    axes = r*p['log_scale'].exp()[:, None, :]
    cov = axes @ axes.transpose(1, 2)
    geom = torch.cat((p['xyz'], cov[:, [0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]],
                      p['opacity'].sigmoid()[:, None]), 1)
    colors = torch.cat((p['dc'][:, None], p['sh']), 1)
    if geom.shape != (n, 10) or colors.shape != (n, coeffs, 3):
        raise ValueError('Invalid Gaussian dimensions')
    arrays = [a.numpy().astype('<f4', copy=False) for a in (p['replay'], geom, colors)]
    if not all(np.isfinite(a).all() for a in arrays):
        raise ValueError('Non-finite parameters')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as f:
        f.write(struct.pack('<8s4I', b'RVGS0001', n, frames, tracks, coeffs))
        times.tofile(f)
        ids.numpy().astype('<u4').tofile(f)
        for a in arrays:
            a.tofile(f)
    print(f'{n} Gaussians, {frames} frames, {tracks-1} instance slots, {coeffs} SH coefficients')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    export(args.model, args.output)
