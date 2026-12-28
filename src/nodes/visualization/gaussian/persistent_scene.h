#pragma once
#include "camera_surface.h"
#include "gaussian_packet.h"
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace lidar_core::nodes::view {

// Short-lived world-coordinate surfels used only by free-view rendering.
// Direct mapping bounds storage and lookup work. Collisions may evict a
// hypothesis, but never fuse observations from different voxels.
class PersistentScene {
    using V=cv::Vec3f;
    struct Cell {
        Splat p{};
        uint64_t frame=0;
        unsigned support=0;
    };
    struct Box {
        V center,extent;
        float c,s;
        bool contains(V p) const {
            const auto d=p-center;
            return std::abs(d[2])<extent[2] && std::abs(c*d[0]+s*d[1])<extent[0] &&
                   std::abs(c*d[1]-s*d[0])<extent[1];
        }
    };
    static constexpr size_t count=32768;
    std::vector<Cell> cells_;
    uint64_t last_=0,stamp_=0;
    core::PoseSource source_{};
    static V xyz(const Splat& p) { return {p.x,p.y,p.z}; }
    static cv::Vec3i voxel(V p) {
        return {cvFloor(p[0]*6.f),cvFloor(p[1]*6.f),cvFloor(p[2]*6.f)};
    }
    static size_t index(cv::Vec3i q) {
        return ((unsigned(q[0])*73856093u)^(unsigned(q[1])*19349663u)^
                (unsigned(q[2])*83492791u))&(count-1);
    }
    static bool compatible(const Splat& a,const Splat& b) {
        const V d=xyz(a)-xyz(b);
        const V n(a.nx,a.ny,a.nz),m(b.nx,b.ny,b.nz);
        const V dc(float(a.r)-b.r,float(a.g)-b.g,float(a.b)-b.b);
        return d.dot(d)<.021f && dc.dot(dc)<3*30*30 &&
            std::abs(n.dot(m))>127*127*.84f && std::abs(d.dot(n))<127*.055f;
    }
    static void combine(Splat& p,const Splat& old,unsigned support) {
        const float w=std::min(.50f,.19f+.07f*support);
        // Smooth only the surface-normal component. Keep the sampling
        // locations along the tangent and the current view-dependent lobe.
        V n(p.nx,p.ny,p.nz);
        const V offset=n*(w*n.dot(xyz(old)-xyz(p))/(127*127));
        p.x+=offset[0]; p.y+=offset[1]; p.z+=offset[2];
        p.r=cv::saturate_cast<uchar>(p.r+w*(int(old.r)-p.r));
        p.g=cv::saturate_cast<uchar>(p.g+w*(int(old.g)-p.g));
        p.b=cv::saturate_cast<uchar>(p.b+w*(int(old.b)-p.b));
        p.radius+=w*(old.radius-p.radius);
    }

    // Fit a shared tangent plane from confirmed, compatible measurements.
    // The signed normal can flip with the camera. Keep the live LiDAR centre.
    static void fitPlane(Splat& p,const Splat& old,unsigned support) {
        if (!(p.normal_scale>0 && p.normal_scale<.5f &&
              old.normal_scale>0 && old.normal_scale<.5f)) return;
        const V n(p.nx,p.ny,p.nz),m(old.nx,old.ny,old.nz);
        const float weight=std::min(3u,support);
        const V axis=cv::normalize(n+m*(n.dot(m)<0 ? -weight : weight));
        const float residual=axis.dot(xyz(p)-xyz(old))/std::max(.03f,p.radius);
        const float variance=(p.normal_scale*p.normal_scale+weight*old.normal_scale*old.normal_scale+
                              std::min(.09f,residual*residual))/(1+weight);
        p.normal_scale=std::clamp(std::sqrt(variance),.06f,.48f);
        p.nx=std::lround(127*axis[0]);
        p.ny=std::lround(127*axis[1]);
        p.nz=std::lround(127*axis[2]);
    }

    enum class Evidence { Unknown, Occluded, Free, Confirmed };
    // All in-frame cameras can veto reuse. A farther return traverses the
    // remembered point (retire it); a nearer one merely occludes it.
    static Evidence check(const CameraSurfaces& s,
                          const std::vector<core::CameraColorObservation>& cams,
                          V local,const Splat& p) {
        bool confirmed=false,hidden=false;
        for (size_t k=0;k<cams.size();++k) {
            const auto& a=cams[k].projection;
            auto row=[&](int j) {
                return a[j]*local[0]+a[j+1]*local[1]+a[j+2]*local[2]+a[j+3];
            };
            const float z=row(8);
            if (!(z>1.5f && z<35)) continue;
            const float u=row(0),v=row(4);
            if (!(u>=0 && v>=0 && u<4*s.width*z && v<4*s.height*z)) continue;
            const int x=std::min(int(u/(4*z)),s.width-1),y=std::min(int(v/(4*z)),s.height-1);
            const auto& g=s.grids[k];
            const int i=y*s.width+x;
            const auto& q=g[i];
            const float eps=.14f+.012f*z;
            auto agrees=[&](const SurfaceVertex& sample) {
                if (sample.kind==SurfaceVertex::Traffic || sample.kind==SurfaceVertex::Sky ||
                    !(std::abs(sample.camera_z-z)<eps)) return false;
                const V dc=V(sample.bgr)-V(p.b,p.g,p.r);
                return dc.dot(dc)<3*44*44;
            };
            if (q.kind==SurfaceVertex::Traffic || q.kind==SurfaceVertex::Sky)
                return Evidence::Free;
            if (q.camera_z>z+eps) return Evidence::Free;
            if (q.camera_z>0) {
                if (!agrees(q)) hidden=true;
                else confirmed=true;
            } else if (x>0 && x+1<s.width && y>0 && y+1<s.height) {
                // Only bridge narrow holes with support on opposite sides.
                if ((agrees(g[i-1]) && agrees(g[i+1])) ||
                    (agrees(g[i-s.width]) && agrees(g[i+s.width]))) confirmed=true;
            }
        }
        return hidden ? Evidence::Occluded : confirmed ? Evidence::Confirmed : Evidence::Unknown;
    }

public:
    int retained=0,fused=0,restored=0;

    void update(Points& points,const CameraSurfaces& surface,
                const std::vector<core::CameraColorObservation>& cams,
                const core::EgoPosePacket& pose,const std::vector<core::Detection>& boxes) {
        retained=fused=restored=0;
        if (!pose.valid || pose.degraded || !core::isFiniteTransform(pose.transform) ||
            cams.empty() || cams.size()!=surface.grids.size() ||
            surface.width<1 || surface.height<1 ||
            std::any_of(surface.grids.begin(),surface.grids.end(),[&](const auto& g) {
                return g.size()!=size_t(surface.width)*surface.height;
            })) {
            cells_.clear();
            return;
        }
        if (pose.reset_map || pose.source!=source_ || pose.frame_id!=last_+1 ||
            pose.timestamp_ns<=stamp_ || pose.timestamp_ns-stamp_>750000000ULL) cells_.clear();
        cells_.resize(count);
        last_=pose.frame_id;
        stamp_=pose.timestamp_ns;
        source_=pose.source;
        const auto& t=pose.transform;
        const V eye(t[3],t[7],t[11]);
        const cv::Matx33f inv(t[0],t[4],t[8],t[1],t[5],t[9],t[2],t[6],t[10]);
        std::vector<Box> masks;
        for (const auto& b:boxes)
            masks.push_back({{b.x,b.y,b.z},{.5f*b.w+.28f,.5f*b.l+.28f,.5f*b.h+.28f},
                             std::cos(b.rt),std::sin(b.rt)});
        auto blocked=[&](V q) {
            return std::any_of(masks.begin(),masks.end(),[&](const Box& b){return b.contains(q);});
        };
        for (auto& p:points) {
            if (p.opacity<80 || !(p.radius>0 && p.radius<.22f)) continue;
            const V d=xyz(p)-eye;
            if (!(d.dot(d)<34*34)) continue;
            const auto key=voxel(xyz(p));
            auto& cell=cells_[index(key)];
            if (cell.support && cell.frame==last_) continue;
            const V local=inv*d;
            if (blocked(local)) continue;
            const bool same=cell.support && voxel(xyz(cell.p))==key;
            if (!same && cell.support>=2 && last_-cell.frame<=2) continue;
            // Require fresh source evidence even for neural candidates.
            // Synthetic fills, masked objects and unsupported atlas points
            // cannot keep the cache alive.
            if (check(surface,cams,local,p)!=Evidence::Confirmed) continue;
            unsigned n=1;
            if (same && last_-cell.frame<=4 && compatible(p,cell.p)) {
                const auto current=xyz(p);
                combine(p,cell.p,cell.support);
                // V5.7 protects raw LiDAR anchors. Apply temporal colour and
                // covariance smoothing without displacing the output centre.
                if (surface.version>=57) {
                    p.x=current[0]; p.y=current[1]; p.z=current[2];
                }
                if (surface.temporal_covariance && surface.version>=57) fitPlane(p,cell.p,cell.support);
                n=std::min(8u,cell.support+1);
                ++fused;
            }
            cell={p,last_,n};
        }
        for (auto& cell:cells_) {
            if (!cell.support) continue;
            const auto age=last_-cell.frame;
            if (!age) { ++retained; continue; }
            const auto d=xyz(cell.p)-eye;
            if (age>(cell.support<2?2u:9u) || d.dot(d)>34*34) {cell.support=0;continue;}
            const V local=inv*d;
            if (blocked(local)) {cell.support=0;continue;}
            const auto evidence=check(surface,cams,local,cell.p);
            if (evidence==Evidence::Free) {cell.support=0;continue;}
            ++retained;
            if (evidence!=Evidence::Confirmed || cell.support<2 || restored>=2048) continue;
            // Never feed restored samples back into this or another cache.
            auto p=cell.p;
            p.opacity=cv::saturate_cast<uchar>(p.opacity*(.74f-.06f*float(age)));
            points.push_back(p);
            ++restored;
        }
    }
};
} // namespace lidar_core::nodes::view
