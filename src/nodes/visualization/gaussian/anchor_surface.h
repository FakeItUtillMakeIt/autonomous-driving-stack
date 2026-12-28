#pragma once
#include <opencv2/core.hpp>
#include <cmath>
#include <algorithm>

namespace lidar_core::nodes::view {

// V4.1. A small edge-aware inverse-Z field between neighboring laser
// returns. Use only current, measured endpoints. Never propagate a previous
// interpolation, and never bridge a closer depth or an image silhouette.
inline size_t anchorSurface(cv::Mat1f& inv, const cv::Mat1f& anchors,
                            const cv::Mat1b& live, const cv::Mat3b& rgb) {
    const int w=inv.cols, h=inv.rows;
    cv::Mat1f vote(inv.size(),0.f), weight(inv.size(),0.f);
    auto distance=[](cv::Vec3b a,cv::Vec3b b) {
        return std::abs(a[0]-b[0])+std::abs(a[1]-b[1])+std::abs(a[2]-b[2]);
    };
    for (int y=0;y<h;++y) for (int x=0;x<w;++x) {
        if (!live(y,x)) continue;
        const float z=anchors(y,x);
        if (!(z>1.5f && z<35)) continue;
        // Rings are much closer horizontally than vertically. At depth
        // boundaries, look no farther than the first return on each ray.
        for (int axis=0;axis<2;++axis) {
            const int dx=axis==0,dy=axis==1;
            const int limit=axis?std::min(h-1-y,9):std::min(w-1-x,5);
            int span=1;
            while (span<=limit && !live(y+dy*span,x+dx*span)) ++span;
            if (span>limit) continue;
            const int u=x+dx*span,v=y+dy*span;
            const float other=anchors(v,u);
            if (!(other>1.5f && std::abs(z-other)<.075f+.045f*std::min(z,other))) continue;
            const float a=inv(y,x),b=inv(v,u);
            if (!(a>0 && b>0 && std::abs(z*a-1)<.31f && std::abs(other*b-1)<.31f)) continue;
            // Local agreement supports true edges that monocular smoothing
            // displaced, even if the two returns differ in brightness.
            vote(y,x)+=2.f/z; weight(y,x)+=2;
            vote(v,u)+=2.f/other; weight(v,u)+=2;
            if (span<2 || distance(rgb(y,x),rgb(v,u))>100) continue;
            int i=1;
            for (;i<span;++i) {
                const int xx=x+dx*i,yy=y+dy*i;
                const float f=float(i)/span;
                const float estimate=(1-f)/z+f/other;
                const float d=inv(yy,xx);
                if (!(d>0 && std::abs(d-estimate)<.145f*estimate) ||
                    distance(rgb(yy,xx),rgb(yy-dy,xx-dx))>96 ||
                    std::min(distance(rgb(yy,xx),rgb(y,x)),distance(rgb(yy,xx),rgb(v,u)))>68) break;
            }
            if (i<span || distance(rgb(v,u),rgb(v-dy,u-dx))>96) continue;
            for (int j=1;j<span;++j) {
                const int xx=x+dx*j,yy=y+dy*j;
                const float f=float(j)/span;
                const float k=1.6f/(1+.09f*span);
                vote(yy,xx)+=k*((1-f)/z+f/other);
                weight(yy,xx)+=k;
            }
        }
    }
    // Transfer a bounded residual to nearby rays of the same surface.
    // A lone historical return cannot seed the correction. It must agree
    // with an adjacent measurement, and must not conflict with live LiDAR.
    cv::Mat1f correction(inv.size(),0.f), mass(inv.size(),0.f);
    for (int y=1;y<h-1;++y) for (int x=1;x<w-1;++x) {
        const float z=anchors(y,x);
        if (!(z>2 && z<37)) continue;
        const float d=inv(y,x);
        const bool fresh=live(y,x);
        if (!(d>0 && std::abs(z*d-1)<(fresh?.42f:.21f))) continue;
        int support=0;
        bool closer=false;
        const float band=.14f+.03f*z;
        for (int j=y-1;j<=y+1;++j) for (int i=x-1;i<=x+1;++i) {
            const float b=anchors(j,i);
            if (!(b>0) || (i==x && j==y)) continue;
            if (live(j,i) && b<z-band) closer=true;
            if (std::abs(z-b)<band) support+=live(j,i)?2:1;
        }
        if (!support || (!fresh && (support<2 || closer))) continue;
        const float residual=1/z-d;
        const int r=fresh?3:2;
        for (int j=std::max(0,y-r);j<=std::min(h-1,y+r);++j)
            for (int i=std::max(0,x-r);i<=std::min(w-1,x+r);++i) {
                const int rr=(i-x)*(i-x)+(j-y)*(j-y);
                if (rr>r*r || (rr && live(j,i))) continue;
                const float q=inv(j,i);
                if (!(q>0 && std::abs(q-d)<.11f*d)) continue;
                if (rr && (std::abs(z*q-1)>.26f ||
                    (anchors(j,i)>0 && std::abs(anchors(j,i)-z)>band))) continue;
                const int dc=distance(rgb(j,i),rgb(y,x));
                if (dc>95) continue;
                const float k=(fresh?3.2f:1.0f)/((1+.24f*rr)*(1+.0006f*dc*dc));
                correction(j,i)+=k*residual;
                mass(j,i)+=k;
            }
    }
    size_t count=0;
    for (int y=0;y<h;++y) for (int x=0;x<w;++x) {
        const float wgt=weight(y,x);
        if (wgt==0 && mass(y,x)==0) continue;
        inv(y,x)+=(vote(y,x)-wgt*inv(y,x)+correction(y,x))/(1+wgt+mass(y,x));
        ++count;
    }
    return count;
}
} // namespace lidar_core::nodes::view
