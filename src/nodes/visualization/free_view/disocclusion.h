#pragma once
#include "nodes/visualization/gaussian/camera_surface.h"
#include "raster.h"
#include <opencv2/imgproc.hpp>

namespace lidar_core::nodes::view {

// A hypothesis for reading a historical RGB-D sample. Only the colour is
// returned to the display. Neither this depth nor a synthetic point is stored.
struct GapRay {
    float z=0;
    int x=0,y=0,span=0;
};

inline GapRay gapRay(const cv::Mat1f& depth,int x,int y,int radius,int extra=0) {
    GapRay edge[4]{};
    int n=0;
    for (auto dir:{cv::Point(-1,0),cv::Point(1,0),cv::Point(0,-1),cv::Point(0,1)}) {
        for (int j=1;j<=radius+extra;++j) {
            const int u=x+dir.x*j,v=y+dir.y*j;
            if (unsigned(u)>=unsigned(depth.cols) || unsigned(v)>=unsigned(depth.rows)) break;
            const float z=depth(v,u);
            if (z>1.e20f) continue;
            if (z>1.5f && z<42) edge[n]={z,u,v};
            break;
        }
        ++n;
    }
    // Find two independent rays agreeing in depth. At a silhouette prefer
    // the farther layer and require confirmation in the source camera.
    GapRay best{},wide{};
    for (int i=0;i<4;++i) for (int j=i+1;j<4;++j) {
        const auto a=edge[i],b=edge[j];
        if (!a.z || !b.z || std::abs(a.z-b.z)>.09f+.024f*std::min(a.z,b.z)) continue;
        const int da=std::abs(x-a.x)+std::abs(y-a.y),db=std::abs(x-b.x)+std::abs(y-b.y);
        const float z=(da+db)/(db/a.z+da/b.z);
        auto& candidate=std::max(da,db)>radius ? wide : best;
        if (z>candidate.z) {
            candidate=da<=db?a:b;
            candidate.z=z;
            candidate.span=std::max(da,db);
        }
    }
    return best.z ? best : wide;
}

inline bool verifiedTexture(const TextureFrame& frame,const cv::Vec3f& world,
                            const cv::Vec3b& border,cv::Vec3b& sample) {
    const auto q=frame.project_rays*(world-frame.eye);
    if (!(q[2]>1.5f)) return false;
    const int w=frame.pixels.cols/4,h=frame.pixels.rows/4;
    const float u=q[0]/q[2],v=q[1]/q[2];
    if (!(u>=1.5f && v>=1.5f && u<4*w-2.5f && v<4*h-2.5f) ||
        frame.grid.size()!=size_t(w)*h) return false;
    const int x=int((u-1.5f)*.25f), y=int((v-1.5f)*.25f);
    if (x>=w-1 || y>=h-1) return false;
    const int index=y*w+x;
    const float tolerance=.11f+.027f*q[2];
    for (const int i:{index,index+1,index+w,index+w+1}) {
        const auto& a=frame.grid[i];
        if (a.kind==SurfaceVertex::Traffic || a.kind==SurfaceVertex::Sky ||
            !(std::abs(a.camera_z-q[2])<tolerance)) return false;
    }
    const unsigned c=sampleSource(frame.pixels.data,4*w,4*h,u,v);
    const cv::Vec3b value(uchar(c&255),uchar((c>>8)&255),uchar((c>>16)&255));
    const auto diff=cv::Vec3f(value)-cv::Vec3f(border);
    if (diff.dot(diff)>9600.f) return false;
    sample=value;
    return true;
}

// Inverse-warp only at unresolved pixels with a bracketed depth, after the
// colour pyramid. Read edge colours exclusively from pixels with finite Z.
inline int resolveDisocclusions(const CameraSurfaces& s,const MeshView& view,
                               const cv::Mat1f& depth,const cv::Mat1f& limit,cv::Mat& img,
                               int* paired=nullptr,int* extended=nullptr) {
    if (paired) *paired=0;
    if (extended) *extended=0;
    using V=cv::Vec3f;
    const V eye(view.eye),forward(view.axes+6);
    const V dx=V(view.axes)*(1.f/view.focal),dy=V(view.axes+3)*(-1.f/view.focal);
    const V base=forward-dx*((view.width-1)*.5f)-dy*((view.height-1)*.5f);
    const int radius=std::clamp(view.height/90,4,10);
    // Select nearby cameras spanning distinct headings, including lateral
    // views. A second forward view can see around a near occluder.
    std::vector<std::pair<float,const TextureFrame*>> ranked;
    for (const auto& candidate:s.candidates) {
        const V d=eye-candidate->eye;
        const float cosine=candidate->forward.dot(forward);
        if (d.dot(d)>144 || cosine<.05f || candidate->pixels.empty() ||
            !candidate->pixels.isContinuous()) continue;
        ranked.emplace_back(d.dot(d)+12*(1-cosine),candidate.get());
    }
    std::sort(ranked.begin(),ranked.end(),[](const auto& a,const auto& b){
        return a.first!=b.first?a.first<b.first:a.second->uid>b.second->uid;
    });
    std::vector<const TextureFrame*> sources;
    for (const auto& r:ranked) {
        int similar=0;
        bool same=false;
        for (auto* old:sources) if (old->forward.dot(r.second->forward)>.92f) {
            ++similar;
            const auto delta=old->eye-r.second->eye;
            if (delta.dot(delta)<1.44f) same=true;
        }
        if (!same && similar<(r.second->forward.dot(forward)>.9f?2:1)) sources.push_back(r.second);
        if (sources.size()==4) break;
    }
    if (sources.empty()) return 0;
    const bool fusion=s.version>=44 && sources.size()>1;
    int counts[4]{},dual[4]{},wide[4]{};
    cv::parallel_for_(cv::Range(0,4),[&](cv::Range r) {
        for (int k=r.start;k<r.end;++k) {
            int count=0;
            for (int y=depth.rows*k/4;y<depth.rows*(k+1)/4;++y) {
                auto* row=img.ptr<cv::Vec3b>(y);
                const auto line=base+dy*y;
                for (int x=0;x<depth.cols;++x) {
                    if (depth(y,x)<1.e20f || (!limit.empty() && limit(y,x)<1.e20f)) continue;
                    const auto ray=gapRay(depth,x,y,radius,fusion?radius/2:0);
                    if (!ray.z || (!limit.empty() && limit(ray.y,ray.x)<1.e20f)) continue;
                    const auto world=eye+(line+dx*x)*ray.z;
                    const auto edge=img.at<cv::Vec3b>(ray.y,ray.x);
                    cv::Vec3b color,first;
                    bool seen=false,confirmed=false;
                    for (auto* src:sources) {
                        if (!verifiedTexture(*src,world,edge,color)) continue;
                        if (!seen) {
                            first=color;
                            seen=true;
                            if (!fusion) break;
                            continue;
                        }
                        const V difference=V(color)-V(first);
                        if (difference.dot(difference)>3*18*18) continue;
                        first=cv::Vec3b(V(first)+.35f*difference);
                        confirmed=true;
                        ++dual[k];
                        break;
                    }
                    // A wider gap must be supported by two geometrically
                    // distinct, photometrically consistent raw RGB-D views.
                    if (!seen || (ray.span>radius && !confirmed)) continue;
                    if (ray.span>radius) ++wide[k];
                    row[x]=first;
                    ++count;
                }
            }
            counts[k]=count;
        }
    });
    for (int k=0;k<4;++k) {
        if (paired) *paired+=dual[k];
        if (extended) *extended+=wide[k];
    }
    return counts[0]+counts[1]+counts[2]+counts[3];
}
} // namespace lidar_core::nodes::view
