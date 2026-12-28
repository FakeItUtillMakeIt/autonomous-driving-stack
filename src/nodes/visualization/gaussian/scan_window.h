#pragma once
#include "camera_surface.h"

namespace lidar_core::nodes::view {
// Static, visualization-only submap. Revoxelize at current range so a distant
// return can migrate between levels as the rig approaches it.
class ScanWindow {
    using V=cv::Vec3f;
    struct Scan { uint64_t timestamp; std::vector<V> points; };
    std::deque<Scan> history_;
    core::EgoPosePacket last_;
    struct Cell { int x,y,z,level; unsigned epoch; };
    std::vector<Cell> table_;
    unsigned epoch_=0;
public:
    using Cloud=std::vector<core::PointXYZI>;
    Cloud update(const Cloud& lidar,const core::EgoPosePacket& pose,
                 const std::vector<core::Detection>& boxes,float height,int version=0) {
        const bool dense=version>=52;
        if (!pose.valid || pose.degraded || pose.reset_map || !last_.valid ||
            pose.frame_id!=last_.frame_id+1 || pose.source!=last_.source ||
            pose.timestamp_ns<=last_.timestamp_ns || pose.timestamp_ns-last_.timestamp_ns>750000000)
            history_.clear();
        last_=pose;
        if (!pose.valid || pose.degraded) return {};
        while (!history_.empty() && pose.timestamp_ns-history_.front().timestamp>(dense?1200000000ULL:2000000000ULL))
            history_.pop_front();
        const auto& t=pose.transform;
        const cv::Matx33f rot(t[0],t[1],t[2],t[4],t[5],t[6],t[8],t[9],t[10]);
        const auto inv=rot.t();
        const V origin(t[3],t[7],t[11]);
        struct Mask { V center,extent; float c,s; };
        std::vector<Mask> masks;
        for (const auto& b:boxes) masks.push_back({{b.x,b.y,b.z},
            {b.w*.5f+.4f,b.l*.5f+.4f,b.h*.5f+.3f},std::cos(b.rt),std::sin(b.rt)});
        auto blocked=[&](const V& p) {
            for (const auto& m:masks) {
                const V q=p-m.center;
                if (std::abs(q[2])<m.extent[2] && std::abs(q[0]*m.c+q[1]*m.s)<m.extent[0] &&
                    std::abs(q[1]*m.c-q[0]*m.s)<m.extent[1]) return true;
            }
            return false;
        };
        Cloud fused;
        fused.reserve(dense?145000:48000);
        if (table_.empty() || !++epoch_) { table_.assign(dense?1<<19:1<<17,{}); epoch_=1; }
        // Newest sweeps preserve every ring. Older sweeps contribute at a
        // lower sampling rate, offset per scan to avoid repeated azimuth gaps.
        int age=0;
        for (auto it=history_.rbegin();it!=history_.rend();++it) {
            ++age;
            const size_t step=dense?(age<=3?1:age<=7?3:6):1;
            for (size_t k=age%step;k<it->points.size();k+=step) {
                const auto& world=it->points[k];
                const V p=inv*(world-origin);
                const float r=p.dot(p);
                if (!(r>5 && r<6400)) continue;
                int level=r<100?0:r<900?1:r<3600?2:3;
                const float scale=float(40>>level);
                int x=cvFloor(p[0]*scale),y=cvFloor(p[1]*scale),z=cvFloor(p[2]*scale);
                auto& cell=table_[(unsigned(x)*73856093u^unsigned(y)*19349663u^
                                   unsigned(z)*83492791u^unsigned(level))&(table_.size()-1)];
                if (cell.epoch==epoch_ && cell.x==x && cell.y==y && cell.z==z && cell.level==level)
                    continue;
                cell={x,y,z,level,epoch_};
                if (!blocked(p)) fused.push_back({p[0],p[1],p[2],0});
            }
        }
        Scan scan{pose.timestamp_ns,{}};
        // Stagger sparse ring samples over time. Keep full live LiDAR separately.
        const size_t budget=dense?48000:3000;
        const size_t stride=std::max<size_t>(1,(lidar.size()+budget-1)/budget);
        scan.points.reserve(lidar.size()/stride+1);
        for (size_t i=pose.frame_id%stride;i<lidar.size();i+=stride) {
            const auto& q=lidar[i];
            const V p(q.x,q.y,q.z);
            if (!(p.dot(p)<6400) || isVehicleReturn(q.x,q.y,q.z,height) || blocked(p)) continue;
            scan.points.push_back(rot*p+origin);
        }
        history_.push_back(std::move(scan));
        if (history_.size()>(dense?12u:20u)) history_.pop_front();
        return fused;
    }
};
} // namespace lidar_core::nodes::view
