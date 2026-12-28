#pragma once
#include "camera_surface.h"
#include <algorithm>
#include <array>
#include <cmath>

namespace lidar_core::nodes::view::atlas {

// Only use raw RGB-D observations as colour references, never atlas tiles.
// One reference per camera, chosen once per page refresh.
inline const TextureFrame* reference(const CameraSurfaces& s,const TextureFrame& current) {
    const TextureFrame* best=nullptr;
    float score=0.f;
    for (const auto& ptr:s.candidates) {
        const auto& f=*ptr;
        if (f.timestamp>=current.timestamp || current.timestamp-f.timestamp>800000000ULL ||
            f.pixels.size()!=current.pixels.size() || f.grid.size()!=current.grid.size()) continue;
        const auto delta=current.eye-f.eye;
        const float distance=delta.dot(delta), cosine=current.forward.dot(f.forward);
        if (distance>12.25f || cosine<.94f) continue;
        const float cost=distance+32*(1-cosine)+float(current.timestamp-f.timestamp)*1.e-9f;
        if (!best || cost<score) { best=&f; score=cost; }
    }
    return best;
}

inline cv::Vec3f centerRgb(const cv::Mat3b& image,float x,float y) {
    const int u=int(x),v=int(y);
    const float ax=x-u,ay=y-v;
    using V=cv::Vec3f;
    return (V(image(v,u))*(1-ax)+V(image(v,u+1))*ax)*(1-ay)+
           (V(image(v+1,u))*(1-ax)+V(image(v+1,u+1))*ax)*ay;
}

// Correct only the DC component of a 7x7-vertex patch. Nine independent
// reprojections must agree on the same static surface and colour offset.
// A constant translation preserves the current observation's spatial detail.
inline cv::Vec3i correction(const TextureFrame& now,const TextureFrame& past,int x,int y) {
    using V=cv::Vec3f;
    const int w=past.pixels.cols/4,h=past.pixels.rows/4;
    std::array<V,9> delta;
    int count=0;
    for (int j=1;j<=5;j+=2) for (int i=1;i<=5;i+=2) {
        const auto& point=now.grid[(y+j)*w+x+i];
        const auto q=past.project_rays*(point.world-past.eye);
        if (!(q[2]>2.f && q[2]<35.f)) continue;
        const float u=q[0]/q[2],v=q[1]/q[2];
        if (!(u>=1.5f && v>=1.5f && u<4*w-2.5f && v<4*h-2.5f)) continue;
        const int a=int((u-1.5f)*.25f),b=int((v-1.5f)*.25f);
        const int k=b*w+a;
        bool valid=true;
        for (int cell:{k,k+1,k+w,k+w+1}) {
            const auto& z=past.grid[cell];
            if (z.kind!=point.kind || !(std::abs(z.camera_z-q[2])<.07f+.014f*q[2])) {
                valid=false; break;
            }
        }
        if (!valid) continue;
        const auto before=centerRgb(past.pixels,u,v);
        const auto after=centerRgb(now.pixels,4*(x+i)+1.5f,4*(y+j)+1.5f);
        const auto d=before-after;
        if (d.dot(d)<=3*25*25) delta[count++]=d;
    }
    if (count<5) return {};
    V mid;
    for (int c=0;c<3;++c) {
        std::array<float,9> values;
        for (int i=0;i<count;++i) values[i]=delta[i][c];
        std::nth_element(values.begin(),values.begin()+count/2,values.begin()+count);
        mid[c]=values[count/2];
    }
    int support=0;
    for (int i=0;i<count;++i) {
        const auto diff=delta[i]-mid;
        support+=diff.dot(diff)<3*7*7;
    }
    if (support<5) return {};
    cv::Vec3i result;
    for (int c=0;c<3;++c) result[c]=std::clamp(cvRound(.35f*mid[c]),-7,7);
    return result;
}

// A foreground occluder must leave the hidden background available for
// disocclusion. Evict only when a coherent *farther* static surface is visible.
inline bool contradicted(const SurfaceVertex& center,const TextureFrame& now) {
    const auto q=now.project_rays*(center.world-now.eye);
    const int w=now.pixels.cols/4,h=now.pixels.rows/4;
    if (!(q[2]>2 && q[2]<30)) return false;
    const float u=q[0]/(4*q[2]),v=q[1]/(4*q[2]);
    if (!(u>=1 && v>=1 && u<w-1 && v<h-1)) return false;
    const int k=int(v)*w+int(u);
    const float z=now.grid[k].camera_z;
    if (!(z>q[2]+.5f+.1f*q[2] && z<35)) return false;
    for (int i:{k,k-1,k+1,k-w,k+w}) {
        const auto& p=now.grid[i];
        if ((p.kind!=SurfaceVertex::Ground && p.kind!=SurfaceVertex::Smooth &&
             p.kind!=SurfaceVertex::Structure && p.kind!=SurfaceVertex::Curb) ||
            !(std::abs(p.camera_z-z)<.12f+.025f*z)) return false;
    }
    return true;
}
} // namespace lidar_core::nodes::view::atlas
