#pragma once
#include "camera_surface.h"
#include "observed_cuda.h"
#include <opencv2/imgproc.hpp>

namespace lidar_core::nodes::view {

// Reject static history and stereo on the projected hull of each detection.
// Live returns on the hull are retained. Clip intersections of box edges with
// the near plane before computing the silhouette, including partially seen cars.
inline cv::Mat1b motionHull(const core::CameraColorObservation& cam,
                            const std::vector<core::Detection>& boxes,cv::Size size) {
    cv::Mat1b blocked(size,uchar(0));
    const cv::Matx34f p(cam.projection.data());
    for (const auto& b:boxes) {
        if (!(b.w>0 && b.l>0 && b.h>0 && std::isfinite(b.x+b.y+b.z+b.w+b.l+b.h+b.rt))) continue;
        const float c=std::cos(b.rt),s=std::sin(b.rt);
        cv::Vec3f q[8];
        std::vector<cv::Point> pixels;
        auto add=[&](cv::Vec3f v) {
            const float u=v[0]/(4*v[2]),w=v[1]/(4*v[2]);
            if (std::isfinite(u+w)) pixels.emplace_back(cvRound(std::clamp(u,-32000.f,32000.f)),
                                                       cvRound(std::clamp(w,-32000.f,32000.f)));
        };
        for (int i=0;i<8;++i) {
            const float dx=(i&1?.5f:-.5f)*b.w,dy=(i&2?.5f:-.5f)*b.l;
            q[i]=p*cv::Vec4f(b.x+c*dx-s*dy,b.y+s*dx+c*dy,b.z+(i&4?.5f:-.5f)*b.h,1);
            constexpr float nearZ=.4f;
            if (q[i][2]>=nearZ) add(q[i]);
            for (int j:{1,2,4}) if (i&j) {
                const auto& a=q[i-j];
                if ((a[2]>=nearZ)!=(q[i][2]>=nearZ))
                    add(a+(q[i]-a)*((nearZ-a[2])/(q[i][2]-a[2])));
            }
        }
        if (pixels.size()<3) continue;
        std::vector<cv::Point> hull;
        cv::convexHull(pixels,hull);
        cv::fillConvexPoly(blocked,hull,cv::Scalar(255));
    }
    return blocked;
}

// Robust local inverse-depth fit from measured rays only. Weighted median
// selects one surface at depth breaks, then a local affine model follows the
// slope of a road or facade. Neither predictions nor fitted neighbours can
// become observations. Live returns are immutable.
inline size_t observedDepth(cv::Mat1f& inv,const cv::Mat1f& anchors,const cv::Mat1b& live,
                            const cv::Mat3b& rgb,cv::Mat1b& blocked,cv::Mat1f& trust,
                            CameraSurfaces::DepthStats& stats,bool fast=false) {
    struct Hit { float z,w,x,y; bool live; };
    trust=cv::Mat1f(inv.size(),0.f);
    // Compute the complete sky exclusion mask before any neighbour lookup.
    for (int y=0;y<inv.rows*.43f;++y) for (int x=0;x<inv.cols;++x) {
        const auto color=rgb(y,x);
        if (!live(y,x) && inv(y,x)<1/35.f && color[2]>153 && color[1]>135 &&
            color[2]+9>=color[0] && color[1]<color[2]+10) blocked(y,x)=255;
    }
    if (fast && inv.isContinuous() && anchors.isContinuous() && live.isContinuous() &&
        rgb.isContinuous() && blocked.isContinuous() && trust.isContinuous()) {
        ObservedCounts counts{};
        if (observedCuda(inv.cols,inv.rows,inv.ptr<float>(),anchors.ptr<float>(),live.data,
                         rgb.data,blocked.data,trust.ptr<float>(),counts)) {
            stats.live+=counts.live;
            stats.filled+=counts.filled;
            stats.temporal+=counts.temporal;
            return counts.corrected;
        }
    }
    cv::Mat1b active;
    cv::compare(anchors,0,active,cv::CMP_GT);
    cv::dilate(active,active,cv::getStructuringElement(cv::MORPH_RECT,{7,5}));
    // The 5-row strip is shared by every query in this output row.
    // Pack valid returns by column so each 7x5 window becomes one contiguous
    // interval. No resampling or restriction of the neighbourhood is needed.
    struct Return { int x,dy; float z; cv::Vec3b color; bool fresh; };
    std::vector<Return> strip;
    std::vector<int> start;
    if (fast) {
        strip.reserve(5*inv.cols);
        start.resize(inv.cols+1);
    }
    // Integer squared radius <= 13 and RGB L1 <= 765. At r>1 only
    // differences up to 175 contribute. Avoid division per lookup.
    struct WeightTable {
        float value[2*766+12*176];
        WeightTable() {
            for (int r=0;r<=13;++r) for (int d=0;d<(r<2?766:176);++d)
                value[offset(r)+d]=1.f/((.55f+r)*(1+.00022f*d*d));
        }
        static int offset(int r) { return r<2?r*766:1532+(r-2)*176; }
    };
    static const WeightTable table;
    size_t corrected=0;
    for (int y=0;y<inv.rows;++y) {
      if (fast) {
        strip.clear();
        for (int x=0;x<inv.cols;++x) {
            start[x]=int(strip.size());
            for (int j=std::max(0,y-2);j<=std::min(inv.rows-1,y+2);++j) {
                const float z=anchors(j,x);
                if (z>1.5f && !blocked(j,x))
                    strip.push_back({x,j-y,z,rgb(j,x),live(j,x)!=0});
            }
        }
        start[inv.cols]=int(strip.size());
      }
      for (int x=0;x<inv.cols;++x) {
        auto& d=inv(y,x);
        if (live(y,x)) {
            ++stats.live;
            if (!(d>0)) ++stats.filled;
            d=1/anchors(y,x);
            trust(y,x)=8;
            continue;
        }
        if (blocked(y,x)) continue;
        if (!active(y,x)) continue;
        const auto color=rgb(y,x);
        Hit hits[35];
        int n=0;
        float weight=0;
        bool uniform=false;
        if (fast) {
            const int begin=start[std::max(0,x-3)],end=start[std::min(inv.cols,x+4)];
            if (end-begin<2) continue;
            float lo=INFINITY,hi=0;
            for (int i=begin;i<end;++i) {
                const auto& p=strip[i];
                const auto& c=p.color;
                const int dx=p.x-x,r=dx*dx+p.dy*p.dy;
                const int delta=std::abs(c[0]-color[0])+std::abs(c[1]-color[1])+std::abs(c[2]-color[2]);
                if (delta>175 && r>1) continue;
                const float w=(p.fresh?1.85f:1.f)*table.value[WeightTable::offset(r)+delta];
                lo=std::min(lo,p.z); hi=std::max(hi,p.z);
                hits[n++]={p.z,w,float(dx),float(p.dy),p.fresh};
                weight+=w;
            }
            if (n<2) continue;
            // Any median on a single layer admits the same returns. Skip
            // sorting only if the monocular rejection thresholds are also
            // independent of that choice, including intervals spanning 1/d.
            const float worst=std::max(std::abs(lo*d-1),std::abs(hi*d-1));
            const float best=std::max(lo*d-1,1-hi*d);
            uniform=hi-lo<=.14f+.062f*lo && (worst<=.20f || best>.45f ||
                    (best>.20f && worst<=.45f));
            if (!uniform) {
                for (int j=1;j<n;++j) {
                    const auto hit=hits[j];
                    int k=j;
                    while (k && hits[k-1].z>hit.z) { hits[k]=hits[k-1]; --k; }
                    hits[k]=hit;
                }
            }
        } else {
            for (int j=std::max(0,y-2);j<=std::min(inv.rows-1,y+2);++j) {
                for (int i=std::max(0,x-3);i<=std::min(inv.cols-1,x+3);++i) {
                    const float z=anchors(j,i);
                    if (!(z>1.5f) || blocked(j,i)) continue;
                    const auto c=rgb(j,i);
                    const int delta=std::abs(c[0]-color[0])+std::abs(c[1]-color[1])+std::abs(c[2]-color[2]);
                    const int r=(j-y)*(j-y)+(i-x)*(i-x);
                    if (delta>175 && r>1) continue;
                    const bool fresh=live(j,i);
                    const float w=(fresh?1.85f:1.f)/((.55f+r)*(1+.00022f*delta*delta));
                    int k=n++;
                    while (k && hits[k-1].z>z) { hits[k]=hits[k-1]; --k; }
                    hits[k]={z,w,float(i-x),float(j-y),fresh};
                    weight+=w;
                }
            }
        }
        if (n<2) continue;
        float half=.5f*weight;
        int mid=0;
        if (!uniform) while (mid+1<n && (half-=hits[mid].w)>0) ++mid;
        const float z=hits[mid].z;
        const float band=.14f+.062f*z;
        float mass=0,sum=0,X=0,Y=0,XX=0,XY=0,YY=0,XD=0,YD=0;
        int count=0;
        bool fresh=false;
        for (int i=0;i<n;++i) {
            const auto& h=hits[i];
            if (std::abs(h.z-z)>band) continue;
            ++count;
            fresh|=h.live;
            const float u=h.w*h.x,v=h.w*h.y,w=h.w/h.z;
            mass+=h.w; sum+=w; X+=u; Y+=v;
            XX+=u*h.x; XY+=v*h.x; YY+=v*h.y;
            XD+=w*h.x; YD+=w*h.y;
        }
        if (count<2 || mass<.12f || mass<.53f*weight) continue;
        // Large monocular errors require several agreeing observations.
        const float delta=std::abs(z*d-1);
        if (delta>.20f && (count<3 || mass<.36f || (!fresh && count<5))) continue;
        if (delta>.45f && (mass<.72f || count<4 || (!fresh && count<6))) continue;
        float estimate=sum/mass;
        if (count>=4) {
            XX+=.08f-X*X/mass; XY-=X*Y/mass; YY+=.08f-Y*Y/mass;
            XD-=X*estimate; YD-=Y*estimate;
            const float det=XX*YY-XY*XY;
            if (det>.01f) {
                const float offset=(X*(YY*XD-XY*YD)+Y*(XX*YD-XY*XD))/(mass*det);
                estimate-=std::clamp(offset,-.04f*estimate,.04f*estimate);
            }
        }
        const float gain=std::min(.985f,mass/(mass+(fresh?.055f:.16f)));
        if (!(d>0)) { d=estimate; ++stats.filled; }
        else d+=gain*(estimate-d);
        trust(y,x)=std::min(6.f,mass);
        stats.temporal+=anchors(y,x)>0;
        ++corrected;
      }
    }
    return corrected;
}
} // namespace lidar_core::nodes::view
