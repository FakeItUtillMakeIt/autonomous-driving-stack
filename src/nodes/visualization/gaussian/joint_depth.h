#pragma once
#include "camera_surface.h"
#include <algorithm>
#include <cmath>

namespace lidar_core::nodes::view {

// Immutable after all six per-camera LiDAR fits finish. Keep the layers
// separate from the output so no update is used as evidence a second time.
struct DepthView {
    cv::Mat1f inv, anchors, trust;
    cv::Mat1b live;
    cv::Mat3b rgb;
    cv::Matx33f rays, project;
    cv::Vec3f eye;
    cv::Mat1b blocked;
};

// Short plane sweep along the calibrated epipolar curve. Use an inverse-Z
// step corresponding to about half a reduced image pixel. Compare local
// contrast across the warped patch to tolerate a constant exposure offset.
inline bool photoMatch(const DepthView& src,const DepthView& dst,int x,int y,
                       cv::Vec3f ray,cv::Vec3f translation,const cv::Matx33f& a,
                       float& residual,float& confidence) {
    using V=cv::Vec3f;
    const int w=src.inv.cols,h=src.inv.rows;
    if (x<1 || x>=w-1 || y<1 || y>=h-1 || src.trust(y,x)>.7f) return false;
    const float d=src.inv(y,x);
    const auto center=ray+translation*d;
    const float du=translation[0]*ray[2]-translation[2]*ray[0];
    const float dv=translation[1]*ray[2]-translation[2]*ray[1];
    const float slope=std::sqrt(du*du+dv*dv)/(4*center[2]*center[2]);
    if (!(slope*d>3)) return false;
    const float step=std::min(.045f*d,.55f/slope);
    auto gray=[](cv::Vec3b c){ return .25f*(int(c[0])+2*int(c[1])+int(c[2])); };
    const int ix[5]={0,-1,1,0,0},iy[5]={0,0,0,-1,1};
    float ref[5],variation=0;
    for (int i=0;i<5;++i) {
        const int u=x+ix[i],v=y+iy[i];
        if (src.blocked(v,u) || std::abs(src.inv(v,u)-d)>.06f*d) return false;
        ref[i]=gray(src.rgb(v,u));
        variation+=std::abs(ref[i]-ref[0]);
    }
    if (variation<44) return false;
    V rays[5];
    for (int i=0;i<5;++i) rays[i]=ray+a*V(4*ix[i],4*iy[i],0);
    float best=1.e6f,runner=1.e6f,base=1.e6f;
    int shift=0,valid=0;
    for (int k=-3;k<=3;++k) {
        const float candidate=d+k*step;
        const auto t=translation*candidate;
        float cost=0,exposure=0;
        int i=0;
        for (;i<5;++i) {
            const auto p=rays[i]+t;
            if (!(p[2]>.25f)) break;
            const float u=(p[0]/p[2]-1.5f)*.25f,v=(p[1]/p[2]-1.5f)*.25f;
            if (!(u>=0 && u<w-1 && v>=0 && v<h-1)) break;
            const int r=int(v),c=int(u),xx=int(u+.5f),yy=int(v+.5f);
            if (dst.blocked(yy,xx)) break;
            // Reject target-side occluders, with tighter tolerances for
            // a measured surface than a weak monocular prediction.
            if (std::abs(dst.inv(yy,xx)*p[2]-candidate)>
                (dst.live(yy,xx)?.035f:.11f)*candidate) break;
            const float fx=u-c,fy=v-r;
            const auto* t0=dst.rgb.ptr<cv::Vec3b>(r)+c;
            const auto* t1=dst.rgb.ptr<cv::Vec3b>(r+1)+c;
            const float value=(1-fy)*((1-fx)*gray(t0[0])+fx*gray(t0[1]))+
                               fy*((1-fx)*gray(t1[0])+fx*gray(t1[1]));
            const float difference=value-ref[i];
            if (!i) {
                exposure=std::clamp(difference,-16.f,16.f);
                cost=.6f*std::abs(difference);
            } else cost+=std::abs(difference-exposure);
        }
        if (i<5) continue;
        ++valid;
        if (!k) base=cost;
        if (cost<best) { runner=best; best=cost; shift=k; }
        else if (cost<runner) runner=cost;
    }
    if (valid<3 || !shift || base>=1.e6f || best>45 || best+6>=base ||
        best+2>=runner || best>.86f*runner) return false;
    residual=shift*step;
    confidence=.8f*(1-best/runner);
    return true;
}


// Combine neighbouring optical depths on the source ray. The relative camera
// transforms below include both rotation and translation in the LiDAR frame.
inline cv::Mat1f jointDepth(const std::vector<DepthView>& layers,size_t index,
                            CameraSurfaces::DepthStats& stats,bool stereo=false,
                            size_t* matches=nullptr) {
    using V=cv::Vec3f;
    const auto& src=layers[index];
    const int w=src.inv.cols,h=src.inv.rows;
    struct Pair {
        const DepthView* other;
        cv::Matx33f a;
        V t,back,step;
    };
    std::vector<Pair> pairs;
    // The frustum in (x,y,inverse Z) is bounded by linear half spaces.
    auto outside=[&](V q,float d) {
        return (q[2]<d ? 1:0)|(q[0]<0 ? 2:0)|(q[1]<0 ? 4:0)|
               (q[0]>=4*w*q[2] ? 8:0)|(q[1]>=4*h*q[2] ? 16:0);
    };
    for (const auto& dst:layers) {
        if (&dst==&src || dst.inv.empty()) continue;
        const auto a=dst.project*src.rays;
        const V t=dst.project*(src.eye-dst.eye);
        int reject=31;
        for (float d:{1/35.f,.5f}) for (int y:{0,h-1}) for (int x:{0,w-1})
            reject&=outside(a*V(4*x+1.5f,4*y+1.5f,1)+t*d,d);
        if (!reject) pairs.push_back({&dst,a,t,src.project*(dst.eye-src.eye),a*V(4,0,0)});
    }
    if (pairs.empty()) return src.inv;
    cv::Mat1f result=src.inv.clone();
    struct Vote { float residual=0, mass=0, min=0, max=0; int count=0; };
    std::vector<Vote> row(w);
    for (int y=0;y<h;++y) {
        std::fill(row.begin(),row.end(),Vote{});
        const float sy=4*y+1.5f;
        for (const auto& pair:pairs) {
            const auto& dst=*pair.other;
            const V base=pair.a*V(1.5f,sy,1);
            // Skip whole non-overlap strips, not just back-facing cameras.
            for (int first=0;first<w;first+=32) {
                const int end=std::min(first+32,w);
                int reject=31;
                for (int x:{first,end-1}) {
                    const V ray=base+pair.step*float(x);
                    reject&=outside(ray+pair.t*(1/35.f),1/35.f);
                    reject&=outside(ray+pair.t*.5f,.5f);
                }
                if (reject) continue;
                for (int x=first;x<end;++x) {
                    const float d=src.inv(y,x);
                    if (!(d>1/35.f && d<.5f) || src.live(y,x) ||
                        (!src.blocked.empty() && src.blocked(y,x))) continue;
                    const V ray=base+pair.step*float(x);
                    const V q=ray+pair.t*d;
                    if (!(ray[2]>.3f && q[2]>d)) continue;
                    const float u=(q[0]/q[2]-1.5f)*.25f,v=(q[1]/q[2]-1.5f)*.25f;
                    if (!(u>=0 && u<w-1 && v>=0 && v<h-1)) continue;
                    const int i=int(u),j=int(v);
                    if (!dst.blocked.empty() && (dst.blocked(j,i) || dst.blocked(j,i+1) ||
                        dst.blocked(j+1,i) || dst.blocked(j+1,i+1))) continue;
                    if (stereo && !src.blocked.empty() && !dst.blocked.empty()) {
                        float correction,confidence;
                        if (photoMatch(src,dst,x,y,ray,pair.t,pair.a,correction,confidence)) {
                            auto& vote=row[x];
                            vote.min=vote.count?std::min(vote.min,correction):correction;
                            vote.max=vote.count?std::max(vote.max,correction):correction;
                            vote.residual+=confidence*correction;
                            vote.mass+=confidence;
                            ++vote.count;
                            if (matches) ++*matches;
                        }
                    }
                    const float a=dst.inv(j,i),b=dst.inv(j,i+1);
                    const float c=dst.inv(j+1,i),e=dst.inv(j+1,i+1);
                    const float lo=std::min({a,b,c,e}),hi=std::max({a,b,c,e});
                    // All four taps must belong to one visible layer.
                    if (!(lo>0 && hi-lo<.04f*lo+.08f*lo*lo)) { ++stats.rejected; continue; }
                    const float fx=u-i,fy=v-j;
                    const float z=1/((1-fy)*(a+fx*(b-a))+fy*(c+fx*(e-c)));
                    const float k=z*d/q[2];
                    if (!(std::abs(k-1)<.055f && z>pair.t[2])) { ++stats.rejected; continue; }
                    // Reproject the sampled 3-D point to the source camera.
                    // k is its scale along the target ray. Back maps the
                    // baseline into the source image's homogeneous coordinates.
                    const V offset=pair.back*((1-k)*d);
                    const float sx=4*x+1.5f, denom=k+offset[2];
                    const float dx=offset[0]-offset[2]*sx,dy=offset[1]-offset[2]*sy;
                    const float err2=dx*dx+dy*dy;
                    if (!(denom>0 && err2<9*denom*denom)) { ++stats.rejected; continue; }
                    const int xx=i+(fx>.5f),yy=j+(fy>.5f);
                    const auto l=src.rgb(y,x),r=dst.rgb(yy,xx);
                    const int dc=std::abs(l[0]-r[0])+std::abs(l[1]-r[1])+std::abs(l[2]-r[2]);
                    const float diff=ray[2]/(z-pair.t[2])-d;
                    if (dc>80 || !(std::abs(diff)<.065f*d) ||
                        (dst.live(yy,xx) && std::abs(dst.anchors(yy,xx)-z)>.12f+.035f*z)) {
                        ++stats.rejected;
                        continue;
                    }
                    const float confidence=1+std::min(2.f,dst.trust(yy,xx));
                    const float weight=.85f*confidence*(1-std::abs(k-1)/.055f)/
                        (1+.0006f*dc*dc+.25f*err2);
                    auto& vote=row[x];
                    vote.min=vote.count?std::min(vote.min,diff):diff;
                    vote.max=vote.count?std::max(vote.max,diff):diff;
                    vote.residual+=weight*diff;
                    vote.mass+=weight;
                    ++vote.count;
                }
            }
        }
        for (int x=0;x<w;++x) {
            const auto& vote=row[x];
            if (!vote.count) continue;
            // Leave locally fitted geometry alone when the other views
            // disagree. Otherwise fuse all votes in a single Jacobi update.
            if (vote.max-vote.min>.045f*src.inv(y,x)) { stats.rejected+=vote.count; continue; }
            result(y,x)+=vote.residual/(1+src.trust(y,x)+vote.mass);
            stats.cross_view+=vote.count;
        }
    }
    return result;
}
} // namespace lidar_core::nodes::view
