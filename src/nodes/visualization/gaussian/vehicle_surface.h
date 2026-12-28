#pragma once

#include <opencv2/core.hpp>
#include <algorithm>
#include <cmath>
#include <vector>
#include <array>
#include <unordered_map>

namespace lidar_core::nodes::view {

// Fit the visible surface of ONE rigid track, in its own metric coordinates.
// The grid only accelerates neighborhood queries. Its cells are not geometry.
class VehicleSurface {
    using V=cv::Vec3f;
    static constexpr float reach=.24f;
    struct Observation {
        V local;
        cv::Vec3b bgr;
        float weight;
        bool lidar;
        int next;
    };
    std::vector<Observation> points_;
    std::vector<int> first_;
    V half_;
    cv::Vec3i count_;
    cv::Vec3i bin(const V& q) const {
        cv::Vec3i b;
        for (int k=0;k<3;++k)
            b[k]=std::clamp(int((q[k]+half_[k])/reach),0,count_[k]-1);
        return b;
    }
    int slot(int x,int y,int z) const {return (x*count_[1]+y)*count_[2]+z;}

public:
    struct Patch {
        V normal{};
        cv::Vec3b bgr{};
        float offset=0, thickness=0;
    };
    void reset(const V& size,size_t capacity) {
        half_=.5f*size;
        for (int i=0;i<3;++i) count_[i]=1+int(size[i]/reach);
        first_.assign(count_[0]*count_[1]*count_[2],-1);
        points_.clear();
        points_.reserve(capacity);
    }
    void observe(V q,cv::Vec3b color,float weight,bool lidar) {
        const auto b=bin(q);
        int& head=first_[slot(b[0],b[1],b[2])];
        points_.push_back({q,color,weight*(lidar?1.f:.22f),lidar,head});
        head=int(points_.size())-1;
    }

    bool fit(V q,cv::Vec3b reference,Patch& out) const {
        if (points_.size()<5) return false;
        const auto b=bin(q);
        float mass=0,coherent=0;
        V center{},color{},diagonal{},cross{};
        int measured=0,support=0;
        for (int x=std::max(0,b[0]-1);x<=std::min(count_[0]-1,b[0]+1);++x)
          for (int y=std::max(0,b[1]-1);y<=std::min(count_[1]-1,b[1]+1);++y)
            for (int z=std::max(0,b[2]-1);z<=std::min(count_[2]-1,b[2]+1);++z)
              for (int i=first_[slot(x,y,z)];i>=0;i=points_[i].next) {
                const auto& p=points_[i];
                const auto d=p.local-q;
                const float kernel=1-d.dot(d)/(reach*reach);
                if (kernel<.08f) continue;
                const float w=p.weight*kernel;
                ++support;
                measured+=p.lidar;
                mass+=w;
                center+=d*w;
                diagonal+=d.mul(d)*w;
                cross+=V(d[0]*d[1],d[0]*d[2],d[1]*d[2])*w;
                const V diff=V(p.bgr)-V(reference);
                if (diff.dot(diff)<40.f*40.f) {
                    coherent+=w;
                    color+=V(p.bgr)*w;
                }
            }
        if (support<5 || measured<2 || mass<.7f) return false;
        // The longest cofactor of the covariance gives the minimum-residual
        // plane along its best-conditioned axis. Reject lines and corners.
        center*=1.f/mass;
        diagonal=diagonal*(1.f/mass)-center.mul(center);
        cross=cross*(1.f/mass)-V(center[0]*center[1],center[0]*center[2],center[1]*center[2]);
        const V a(diagonal[0],cross[0],cross[1]),b1(cross[0],diagonal[1],cross[2]),
                c(cross[1],cross[2],diagonal[2]);
        V n=a.cross(b1);
        for (const auto& alt:{b1.cross(c),c.cross(a)})
            if (alt.dot(alt)>n.dot(n)) n=alt;
        const float trace=diagonal[0]+diagonal[1]+diagonal[2];
        const float min_area=.032f*trace*trace;
        if (!(trace>.0015f && n.dot(n)>min_area*min_area)) return false;
        n*=((n.dot(q)<0?-1.f:1.f)/std::sqrt(n.dot(n)));
        const float residual=n.dot(V(a.dot(n),b1.dot(n),c.dot(n)));
        const float offset=n.dot(center);
        if (residual>.000625f || residual>.055f*trace || std::abs(offset)>.035f) return false;
        out.normal=n;
        out.offset=offset;
        out.thickness=std::clamp(std::sqrt(std::max(0.f,residual))/.074f,.16f,.36f);
        out.bgr=coherent>0 ? cv::Vec3b(.7f*V(reference)+(.3f/coherent)*color) : reference;
        return true;
    }
};

// Refine a detector's translation using the same rigid track's measured
// shell. Each 20 cm tangential bin votes at most once, and only along
// its face normal. A planar side panel cannot constrain forward motion.
class BodyRegistration {
    using V=cv::Vec3f;
    struct Bin {
        V q;
        cv::Vec3b bgr;
        float error=1.f,offset=0;
    };
    std::unordered_map<int,Bin> bins_;
    V size_;
    int key(const V& q,int& axis) const {
        axis=0;
        for (int a=1;a<3;++a)
            if (std::abs(q[a])/size_[a]>std::abs(q[axis])/size_[axis]) axis=a;
        if (std::abs(q[axis])<.30f*size_[axis] || (axis==2 && q[2]<0)) return -1;
        const int face=axis*2+(q[axis]>0);
        return (face*128+int((q[(axis+1)%3]+8)*5))*128+int((q[(axis+2)%3]+8)*5);
    }
public:
    explicit BodyRegistration(V size):size_(size) {}
    void reference(V q,cv::Vec3b color) {
        int a;
        const int k=key(q,a);
        if (k<0) return;
        auto inserted=bins_.emplace(k,Bin{q,color});
        auto& b=inserted.first->second;
        if (std::abs(q[a])>std::abs(b.q[a])) b={q,color};
    }
    void observe(V q,cv::Vec3b color) {
        int a;
        const auto it=bins_.find(key(q,a));
        if (it==bins_.end()) return;
        auto& b=it->second;
        const V dc=V(color)-V(b.bgr);
        V delta=q-b.q;
        const float move=delta[a];
        delta[a]=0;
        const float error=delta.dot(delta);
        if (std::abs(move)>.14f || dc.dot(dc)>3*40*40 || error>=.15f*.15f || error>=b.error)
            return;
        b.error=error;
        b.offset=move;
    }
    V solve() const {
        std::array<std::vector<float>,3> residuals;
        for (const auto& entry:bins_)
            if (entry.second.error<1)
                residuals[entry.first/(128*128*2)].push_back(entry.second.offset);
        V offset{};
        for (int a=0;a<3;++a) {
            auto& r=residuals[a];
            if (r.size()<5) continue;
            auto middle=r.begin()+r.size()/2;
            std::nth_element(r.begin(),middle,r.end());
            const float median=*middle;
            if (std::abs(median)<.012f || std::abs(median)>.12f) continue;
            int consistent=0;
            for (auto d:r) consistent+=std::abs(d-median)<.032f;
            if (consistent>=5 && size_t(consistent)*4>=3*r.size()) offset[a]=median;
        }
        return offset.dot(offset)<.14f*.14f ? offset : V{};
    }
};
} // namespace lidar_core::nodes::view
