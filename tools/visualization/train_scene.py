"""Train a feed-forward, LiDAR-anchored multi-view Gaussian decoder.

Input fields are exported directly by DenseSplats::describe. Supervision comes
from a later, unseen image and LiDAR scan. No scene IDs or world coordinates
are inputs to the learned layers.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

TAPS = [(0,0),(2,0),(-2,0),(0,2),(0,-2),(2,2),(-2,2),(2,-2),(-2,-2)]


def batches(scene, path):
    from train_gaussian_head import project
    frames = json.loads((scene/"cameras.json").read_text())["frames"]
    pose = np.loadtxt(scene/"poses.csv", dtype=np.float32)
    src = np.memmap(path, mode="r", dtype="<f4").reshape(-1,72)
    ids = src[:,0]
    assert np.all(np.diff(ids)>=0) and ids[-1] < len(frames)
    at = np.searchsorted(ids, np.arange(len(frames)))
    split = int(.8*len(frames))
    for i in range(1,len(frames)):
        if i == split:
            continue
        assert pose[i,0] == frames[i]["frame_id"] == i
        t = pose[i,1:].reshape(3,4)
        cloud = np.fromfile(scene/f"pointcloud/{i:06d}.bin","<f4").reshape(-1,4)[:,:3]
        samples = src[at[i-1]:at[i]]
        for k,cam in enumerate(frames[i]["cameras"]):
            rows = samples[samples[:,1]==k]
            if not len(rows):
                continue
            img = cv2.imread(str(scene/cam["image"]),cv2.IMREAD_REDUCED_COLOR_4)
            h,w = img.shape[:2]
            p = np.array(cam["projection"],np.float32).reshape(3,4)
            p[:2] *= .25
            uv,z,_ = project(cloud,p,w,h,0)
            buf = np.full(((h+2)//3,(w+2)//3),np.inf,np.float32)
            np.minimum.at(buf,(uv[:,1]//3,uv[:,0]//3),z)
            local = (rows[:,2:5]-t[:,3]) @ t[:,:3]
            xy,d,ok = project(local,p,w,h,3)
            x,y = xy.T
            dz = buf[y//3,x//3]-d
            good = np.isfinite(dz)
            if not good.any():
                continue
            x,y,d,dz = x[good],y[good],d[good],dz[good]
            rows = rows[ok][good]
            # Local linear projection at the measured anchor (pixels per metre).
            q = local[ok][good] @ p[:,:3].T+p[:,3]
            uv = q[:,:2]/d[:,None]
            a = p[:,:3] @ t[:,:3].T
            jac = (a[None,:2]-uv[:,:,None]*a[2])/d[:,None,None]
            pixels = np.stack([img[y+j,x+b,::-1] for b,j in TAPS],axis=1)/np.float32(255)
            delta = np.column_stack((x+.5,y+.5))-uv
            yield np.column_stack((rows,jac.reshape(-1,6),np.tile(a[2],(len(x),1)),delta,d,dz,
                                   pixels.reshape(-1,len(TAPS)*3),np.full(len(x),i>split))).astype(np.float32)


class ViewDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Linear(12,12)
        self.fuse = nn.Linear(40,32)
        self.out = nn.Linear(32,11)

    def forward(self,rows):
        views = rows[:,24:72].reshape(-1,4,12)
        valid = views[:,:,11:]
        latent = F.relu(self.encode(views))*valid
        mean = latent.sum(1)/valid.sum(1).clamp_min(1)
        x = torch.cat((rows[:,8:24],mean,latent.amax(1)),1)
        return self.out(F.relu(self.fuse(x)))


def objective(rows,y,taps):
    # Three centre offsets, normal tilt in the tangent plane, two scales,
    # opacity and RGB. The normal specifies a rotation of an axisymmetric ellipsoid.
    shift = .075*y[:,:3].tanh()*(1-rows[:,11:12])
    n = rows[:,20:23]
    ref = torch.zeros_like(n)
    ref[:,2] = (n[:,2].abs()<.9).float()
    ref[:,0] = 1-ref[:,2]
    u = F.normalize(torch.cross(n,ref,dim=1),dim=1)
    v = torch.cross(n,u,dim=1)
    n = F.normalize(n+.35*(u*y[:,3:4].tanh()+v*y[:,4:5].tanh()),dim=1)
    radius = rows[:,13]*.2*(1+.45*y[:,5].tanh())
    thickness = (rows[:,23]+.22*y[:,6].tanh()).clamp(.06,.9)
    alpha = torch.sigmoid(y[:,7]+1)
    base = rows[:,5:8]/255
    color = (base+.16*y[:,8:11].tanh()).clamp(0,1)
    j = rows[:,72:78].view(-1,2,3)
    delta = taps+rows[:,None,81:83]-(j@shift[:,:,None]).transpose(1,2)
    jn = j@n[:,:,None]
    cov = (j@j.transpose(1,2)-(1-thickness.square())[:,None,None]*(jn@jn.transpose(1,2)))
    cov = cov*radius[:,None,None].square()
    a,b,c = cov[:,0,0]+.25,cov[:,0,1],cov[:,1,1]+.25
    dx,dy = delta.unbind(2)
    dist = (c[:,None]*dx.square()-2*b[:,None]*dx*dy+a[:,None]*dy.square())/(a*c-b*b).clamp_min(.01)[:,None]
    footprint = alpha[:,None]*torch.exp(-.5*dist)
    target = rows[:,85:112].reshape(-1,9,3)
    diff = (base[:,None]-target).abs().mean(2)
    zerr = rows[:,84]
    visibility = torch.exp(-zerr.abs()/(.22+.02*rows[:,83]))
    match = torch.exp(-diff/.16)*visibility[:,None]
    # Local projected RGB / coverage and metric depth losses. Mask occlusions.
    fit = (footprint-match).square().mean()
    rgb = ((color[:,None]-target).abs().mean(2)*match).mean()
    geo = (((shift*rows[:,78:81]).sum(1)-zerr.clamp(-.15,.15)).abs()*match[:,0]).mean()
    return fit+.6*rgb+.4*geo+.0004*y.square().mean()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("scene",type=Path)
    parser.add_argument("samples",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--epochs",type=int,default=18)
    args=parser.parse_args()
    torch.manual_seed(2026)
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    device="cuda" if torch.cuda.is_available() else "cpu"
    rows=torch.from_numpy(np.concatenate(list(batches(args.scene,args.samples)))).to(device)
    assert torch.isfinite(rows).all()
    train=rows[rows[:,-1]==0]
    val=rows[rows[:,-1]==1]
    assert len(train)>1000 and len(val)>100
    print("Samples",train.shape,val.shape,"device",device,flush=True)
    taps=torch.tensor(TAPS,device=device,dtype=torch.float32)[None]
    net=ViewDecoder().to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.005)
    for epoch in range(args.epochs):
        for r in train[torch.randperm(len(train),device=device)].split(8192):
            opt.zero_grad()
            loss=objective(r,net(r),taps)
            loss.backward()
            opt.step()
        if epoch%5==0:
            print(epoch,float(loss.detach()),flush=True)
    @torch.no_grad()
    def score(mode):
        total=0
        for r in val.split(8192):
            if mode=="single":
                r=r.clone()
                r[:,36:72]=0
            y=net(r) if mode!="prior" else torch.zeros(len(r),11,device=device)
            total+=float(objective(r,y,taps))*len(r)
        return total/len(val)
    stats=dict(scene=args.scene.name,train=len(train),validation=len(val),prior=score("prior"),
               single=score("single"),multiview=score("multi"),overlap=int(rows[:,47].sum()),
               temporal=int(rows[:,59].sum()))
    print(stats,flush=True)
    if stats["multiview"]>=stats["prior"]:
        raise ValueError("No gain over initialized geometry")
    net.cpu()
    example=val[0:1].cpu()
    weights=dict(format="rv-multiview-v1",metrics=stats,
                 layers=[dict(weight=l.weight.tolist(),bias=l.bias.tolist()) for l in (net.encode,net.fuse,net.out)],
                 check=dict(features=example[0,8:72].tolist(),expected=net(example)[0].tolist()))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(weights,allow_nan=False,indent=2)+"\n")


if __name__=="__main__":
    main()
