#pragma once
#include "nodes/visualization/gaussian/camera_surface.h"
#include "raster.h"
#include <algorithm>
#include <cmath>

namespace lidar_core::nodes::view {

// The photographs already carry directional light and cast shadows.
// Reinforce only the contact band on a visible road surface. Evaluate
// distance in metres on the fitted ground, including on banked roads.
// Never modify measured depths, learned appearance or temporal buffers.
inline void sceneLight(const CameraSurfaces& s,const MeshView& view,
                       const cv::Mat1f& depth,cv::Mat& img) {
    if (s.occluders.empty() || !(view.focal>0) || img.type()!=CV_8UC3 ||
        depth.size()!=img.size() || img.cols!=view.width || img.rows!=view.height) return;
    using V=cv::Vec3f;
    const V eye(view.eye),right(view.axes),up(view.axes+3),front(view.axes+6);
    const float cx=(view.width-1)*.5f,cy=(view.height-1)*.5f;
    const V dx=right*(1.f/view.focal),dy=up*(-1.f/view.focal);
    const V first=front-dx*cx-dy*cy;
    for (const auto& obj:s.occluders) {
        const auto& b=obj.box;
        if (b.track_id<0 || b.class_id!=0 || obj.model.size()<6 ||
            !(b.w>.6f && b.w<=16 && b.l>.6f && b.l<=16 && b.h>.5f && b.h<=8)) continue;
        const float shift=s.plane.dot(V(b.x,b.y,1))-(b.z-.5f*b.h);
        if (!(std::abs(shift)<.36f)) continue;
        const auto& corner=obj.corners;
        const V u=(corner[1]-corner[0])*(1.f/b.w);
        const V v=(corner[2]-corner[0])*(1.f/b.l);
        const V n=(corner[4]-corner[0])*(1.f/b.h);
        const float c=std::cos(b.rt),r=std::sin(b.rt);
        const float a=s.plane[0]*c+s.plane[1]*r,d=s.plane[1]*c-s.plane[0]*r;
        const V ground=n-u*a-v*d;
        const V center=.5f*(corner[0]+corner[3])+n*shift-eye;
        const float offset=center.dot(ground),z=center.dot(front);
        if (!(offset<-.25f && z>2 && z<std::min(40.f,view.far_plane))) continue;
        const float halfU=b.w*.5f,halfV=b.l*.5f,falloff=.44f;
        const V ex=(u+n*a)*(halfU+falloff),ey=(v+n*d)*(halfV+falloff);
        float x0=float(img.cols),x1=-1,y0=float(img.rows),y1=-1;
        bool visible=true;
        for (int j=0;j<4;++j) {
            const V p=center+(j&1 ? ex:-ex)+(j&2 ? ey:-ey);
            const float range=p.dot(front);
            if (!(range>1)) { visible=false; break; }
            const float x=cx+p.dot(right)*view.focal/range;
            const float y=cy-p.dot(up)*view.focal/range;
            x0=std::min(x0,x); x1=std::max(x1,x);
            y0=std::min(y0,y); y1=std::max(y1,y);
        }
        if (!visible || x0>x1 || y0>y1) continue;
        const int left=cvCeil(std::max(0.f,x0)),top=cvCeil(std::max(0.f,y0));
        const int endX=cvFloor(std::min(float(img.cols-1),x1));
        const int endY=cvFloor(std::min(float(img.rows-1),y1));

        // A single measured observation has opacity 127. Repeated support
        // increases it; stale or inferred observations fade. Ramp strength
        // continuously instead of enabling an opaque shadow per detection.
        float confidence=0;
        for (const auto& p:obj.model) confidence+=std::clamp((p.opacity-80.f)/110.f,0.f,1.f);
        const float strength=.14f*std::min(1.f,confidence/24.f)*(1-std::abs(shift)/.36f);
        if (strength<.01f) continue;
        const float uc=center.dot(u),vc=center.dot(v);
        const V du(dx.dot(u),dx.dot(v),dx.dot(ground));
        for (int y=top;y<=endY;++y) {
            const auto* distances=depth.ptr<float>(y);
            auto* row=img.ptr<cv::Vec3b>(y);
            const V ray=first+dy*y+dx*left;
            V local(ray.dot(u),ray.dot(v),ray.dot(ground));
            for (int x=left;x<=endX;++x,local+=du) {
                const float range=distances[x];
                if (!(range>1 && range<45 && local[2]<-.015f)) continue;
                // Compare both signed height and optical depth. A grazing ray
                // could pass the height test even when it hits another object.
                const float error=std::abs(range*local[2]-offset);
                const float gate=std::min(.10f,-local[2]*(.14f+.018f*range));
                if (error>=gate) continue;
                const float edge=std::max(std::abs(local[0]*range-uc)-halfU,
                                          std::abs(local[1]*range-vc)-halfV);
                if (edge>=falloff) continue;
                auto& bgr=row[x];
                const float luminance=(bgr[0]+2*bgr[1]+bgr[2])*.25f;
                const float light=std::clamp((luminance-35.f)/65.f,0.f,1.f);
                const float t=std::max(0.f,edge/falloff);
                const float gain=1-strength*light*(1-error/gate)*(1-t*t*(3-2*t));
                for (int k=0;k<3;++k) bgr[k]=cv::saturate_cast<uchar>(bgr[k]*gain);
            }
        }
    }
}
} // namespace lidar_core::nodes::view
