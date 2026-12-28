"""Fine tune the online Gaussian decoder against future camera images.

Inputs come from --capture-images. The target frame's RGB/LiDAR is used
for losses only. Rasterize all visible static anchors jointly in target
camera coordinates. Depth ordering and discrete support are piecewise fixed.
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from train_scene import ViewDecoder


def load_decoder(path):
    weights = json.loads(path.read_text())
    if weights["format"] != "rv-multiview-v1" or len(weights["layers"]) != 3:
        raise ValueError("Expected V3+ multi-view weights")
    model = ViewDecoder()
    with torch.no_grad():
        for layer, w in zip((model.encode, model.fuse, model.out), weights["layers"]):
            layer.weight.copy_(torch.tensor(w["weight"]))
            layer.bias.copy_(torch.tensor(w["bias"]))
    return model


def project(points, matrix):
    q = points @ matrix[:, :3].T + matrix[:, 3]
    return q[:, :2] / q[:, 2:3].clip(.01), q[:, 2]


def targets(scene, observations, stride, validation_only=False):
    frames = json.loads((scene / "cameras.json").read_text())["frames"]
    poses = np.loadtxt(scene / "poses.csv", dtype=np.float32)
    data = np.memmap(observations, dtype="<f4", mode="r").reshape(-1, 72)
    ids = data[:, 0]
    if np.any(np.diff(ids) < 0) or ids[0] < 0 or ids[-1] >= len(frames):
        raise ValueError("Capture and scene have incompatible frame indices")
    offsets = np.searchsorted(ids, np.arange(len(frames)))
    cut = int(.8 * len(frames))
    for i in range(1, len(frames), stride):
        if i == cut and not validation_only:
            continue
        if poses[i, 0] != i or frames[i]["frame_id"] != i:
            raise ValueError("Expected consecutive, registered frames")
        samples = data[offsets[i-1]:offsets[i]]
        if not len(samples):
            continue
        pose = poses[i, 1:].reshape(3, 4)
        local = np.eye(4, dtype=np.float32)
        local[:3, :3] = pose[:, :3].T
        local[:3, 3] = -pose[:, :3].T @ pose[:, 3]
        points = np.fromfile(scene / f"pointcloud/{i:06d}.bin", "<f4").reshape(-1, 4)[:, :3]
        for cam in frames[i]["cameras"]:
            img = cv2.imread(str(scene / cam["image"]), cv2.IMREAD_REDUCED_COLOR_4)
            if img is None:
                raise ValueError(cam["image"])
            h, w = img.shape[:2]
            p = np.array(cam["projection"], np.float32).reshape(3, 4)
            p[:2] *= .25
            world = p @ local
            uv, z = project(samples[:, 2:5], world)
            use = ((z > 1.5) & (z < 45) & (uv[:, 0] >= 0) & (uv[:, 0] < w)
                   & (uv[:, 1] >= 0) & (uv[:, 1] < h))
            if use.sum() < 100:
                continue
            pix, d = project(points, p)
            keep = ((d > 1.5) & (pix[:, 0] >= 0) & (pix[:, 0] < w)
                    & (pix[:, 1] >= 0) & (pix[:, 1] < h))
            xy = pix[keep].astype(np.int32)
            depth = np.full((h, w), np.inf, np.float32)
            np.minimum.at(depth, (xy[:, 1], xy[:, 0]), d[keep])
            depth[~np.isfinite(depth)] = 0
            rows = samples[use]
            if not np.isfinite(rows).all():
                raise ValueError("Non-finite observations")
            # Visibility support is fixed by the measured anchors. A model
            # cannot lower loss by hiding a part of the target image.
            mask = np.zeros((h, w), np.uint8)
            x, y = uv[use].astype(np.int32).T
            mask[y, x] = 1
            mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
            yield (validation_only or i > cut), tuple(torch.from_numpy(a) for a in
                (rows, world, img[:, :, ::-1].copy(), depth, mask))


def composite(index, z, alpha, rgb, size):
    # Stable front-to-back order within each pixel, exclusive segmented
    # product of transmittances. Double precision avoids long scan drift.
    order = torch.argsort(z, stable=True)
    order = order[torch.argsort(index[order], stable=True)]
    pix, a = index[order], alpha[order].clamp(0, .995)
    log_t = torch.log1p(-a).double()
    scan = torch.cumsum(log_t, 0) - log_t
    starts = torch.ones_like(pix, dtype=torch.bool)
    starts[1:] = pix[1:] != pix[:-1]
    offset = torch.where(starts, torch.arange(len(pix), device=pix.device), 0).cummax(0).values
    weight = a * torch.exp((scan - scan[offset]).float())
    values = torch.cat((rgb[order], z[order, None], torch.ones_like(a[:, None])), 1)
    acc = values.new_zeros(size, 5).index_add_(0, pix, weight[:, None] * values)
    return acc[:, :4] / acc[:, 4:].clamp_min(.01), acc[:, 4]


def render(rows, p, y, h, w, taps):
    # Same bounded parameters as SceneDecoder::apply, before RGB quantization.
    v = y.tanh()
    centers = rows[:, 2:5] + .075*v[:, :3]*(1-rows[:, 11:12])
    q = centers @ p[:, :3].T + p[:, 3]
    z = q[:, 2].clamp_min(.1)
    uv = q[:, :2] / z[:, None]
    jac = (p[None, :2, :3] - uv[:, :, None]*p[2, :3])/z[:, None, None]
    n = rows[:, 20:23]
    ref = torch.zeros_like(n)
    ref[:, 2] = (n[:, 2].abs() < .9).float()
    ref[:, 0] = 1-ref[:, 2]
    u = F.normalize(torch.cross(n, ref, dim=1), dim=1)
    n = F.normalize(n+.35*(u*v[:, 3:4]+torch.cross(n, u, dim=1)*v[:, 4:5]), dim=1)
    r = rows[:, 13]*.2*(1+.45*v[:, 5])
    thickness = (rows[:, 23]+.22*v[:, 6]).clamp(.06, .9)
    jn = jac @ n[:, :, None]
    cov = jac @ jac.transpose(1, 2) - (1-thickness.square())[:, None, None]*(jn @ jn.transpose(1, 2))
    cov = cov * r[:, None, None].square()
    a, b, c = cov[:, 0, 0]+.3, cov[:, 0, 1], cov[:, 1, 1]+.3
    xy = uv.floor().long()[:, None, :] + taps
    dx, dy = (xy+.5-uv[:, None, :]).unbind(2)
    dist = ((c[:, None]*dx.square()-2*b[:, None]*dx*dy+a[:, None]*dy.square())
            / (a*c-b*b).clamp_min(.01)[:, None])
    alpha = torch.sigmoid(1+y[:, 7:8])*torch.exp(-.5*dist.clamp_min(0))
    color = (rows[:, 5:8]/255 + .16*v[:, 8:11]).clamp(0, 1)
    x, sy = xy.unbind(2)
    keep = (x >= 0) & (x < w) & (sy >= 0) & (sy < h) & (dist < 12)
    i, j = torch.where(keep)
    result, coverage = composite((sy*w+x)[i, j], z[i], alpha[i, j], color[i], w*h)
    return result.reshape(h, w, 4), coverage.reshape(h, w)


def objective(net, example, taps, device):
    rows, p, target, lidar, mask = [x.to(device) for x in example]
    target = target.float()/255
    mask = mask.float()
    h, w = mask.shape
    y = net(rows)
    result, alpha = render(rows, p, y, h, w, taps)
    rgb, depth = result[:, :, :3], result[:, :, 3]
    count = mask.sum().clamp_min(1)
    delta = rgb-target
    mae = (delta.abs().mean(2)*mask).sum()/count
    mse = (delta.square().mean(2)*mask).sum()/count
    gradient = sum((delta.diff(dim=j).abs().mean(2)*mask.narrow(j, 0, mask.size(j)-1)
                    *mask.narrow(j, 1, mask.size(j)-1)).sum()/count for j in (0, 1))
    valid = (lidar > 0).float()*mask
    geo = ((depth-lidar).abs().clamp(max=1)*valid).sum()/valid.sum().clamp_min(1)
    cover = (F.relu(.35-alpha)*mask).sum()/count
    loss = mae+.18*gradient+.06*geo+.09*cover+.00005*y.square().mean()
    return loss, torch.stack((mae, mse, geo, cover, mask.mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=2, action="append", required=True, type=Path,
                        metavar=("SCENE", "OBSERVATIONS"))
    parser.add_argument("--initial", type=Path, default=Path("assets/reality/multiview.json"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    if args.stride < 1 or args.epochs < 1 or (not args.evaluate and not args.output):
        parser.error("Positive stride and epochs required. Specify --output for training.")
    torch.manual_seed(1077)
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = load_decoder(args.initial).to(device)
    grid = torch.arange(-3, 4, device=device)
    taps = torch.cartesian_prod(grid, grid)
    train, val = [], []
    for scene, samples in args.pair:
        for holdout, example in targets(scene, samples, args.stride, args.evaluate):
            (val if holdout else train).append(example)
    if not val or (not args.evaluate and not train):
        raise ValueError("Need camera targets in each requested split")
    print(f"device={device} training={len(train)} validation={len(val)}", flush=True)

    @torch.no_grad()
    def evaluate():
        means = torch.stack([objective(net, ex, taps, device)[1] for ex in val]).mean(0).tolist()
        return dict(mae=means[0], psnr=-10*math.log10(max(1e-12, means[1])),
                    clipped_depth=means[2], coverage_loss=means[3], mask_fraction=means[4])

    before = evaluate()
    print("initial", before, flush=True)
    if args.evaluate:
        return
    opt = torch.optim.AdamW(net.parameters(), lr=.00045)
    for epoch in range(args.epochs):
        total = 0
        for k in torch.randperm(len(train)).tolist():
            opt.zero_grad(set_to_none=True)
            loss, _ = objective(net, train[k], taps, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            total += loss.detach()
        print("epoch", epoch+1, "loss", float(total)/len(train), flush=True)
    after = evaluate()
    print("trained", after, flush=True)
    stats = dict(scenes=[x.name for x, _ in args.pair], train=len(train), validation=len(val),
                 stride=args.stride, epochs=args.epochs, initial=before, trained=after)
    net.cpu()
    example = val[0][0][:1]
    layers = [dict(weight=l.weight.tolist(), bias=l.bias.tolist()) for l in (net.encode, net.fuse, net.out)]
    check = dict(features=example[0, 8:72].tolist(), expected=net(example)[0].tolist())
    model = dict(format="rv-multiview-v1", supervision="joint-image-v1", metrics=stats, layers=layers, check=check)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(model, allow_nan=False, indent=2)+"\n")


if __name__ == "__main__":
    main()
