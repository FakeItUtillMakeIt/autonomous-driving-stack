#pragma once
#include "scene.h"
#include <algorithm>
#include <array>
#include <deque>
#include <limits>

namespace lidar_core::nodes::view {

using History = std::deque<std::shared_ptr<const Scene>>;
using RenderClock = std::chrono::steady_clock;

// Fixed memory even during interactive driving. Upper edges are in tenths of
// a millisecond. The overflow bucket indicates a P95 above 200 ms.
struct FrameTimes {
    std::array<uint64_t,2002> buckets{};
    uint64_t samples=0;
    void observe(RenderClock::duration elapsed) {
        using Tick=std::chrono::duration<int64_t,std::ratio<1,10000>>;
        const auto i=std::chrono::ceil<Tick>(elapsed).count();
        ++buckets[std::clamp<int64_t>(i,0,buckets.size()-1)];
        ++samples;
    }
    double p95ms() const {
        uint64_t target=samples-samples/20;
        for (size_t i=0;i+1<buckets.size();++i) {
            if (buckets[i]>=target) return i*.1;
            target-=buckets[i];
        }
        return std::numeric_limits<double>::infinity();
    }
};

// Geometry stays in world coordinates. Copy only the snapshot handles and
// interpolate the camera anchor and vehicle, never the map or its depth grid.
inline Scene sampleScene(const History& frames, RenderClock::time_point at,
                         bool& interpolated) {
    interpolated=false;
    if (frames.empty()) throw std::invalid_argument("empty scene history");
    auto next=std::upper_bound(frames.begin(),frames.end(),at,
        [](auto time,const auto& frame){return time<frame->sample_time;});
    if (next==frames.begin()) return **next;
    const auto& a=**std::prev(next);
    // Nominally coincident 10 Hz and 30 Hz ticks can differ by nanoseconds.
    constexpr auto epsilon=std::chrono::microseconds(1);
    if (next==frames.end() || at-a.sample_time<epsilon) return a;
    const auto& b=**next;
    if (b.sample_time-at<epsilon) return b;
    const auto span=b.sample_time-a.sample_time;
    if (b.reset_map || b.pose.frame_id!=a.pose.frame_id+1 ||
        a.pose.pose_source!=b.pose.pose_source || span>std::chrono::seconds(1)) return a;
    const float f=std::chrono::duration<float>(at-a.sample_time).count()/
                  std::chrono::duration<float>(span).count();
    interpolated=true;
    Scene out=f<.5f ? a : b;
    auto mix=[f](float x,float y){return x+f*(y-x);};
    out.pose.ego_x=mix(a.pose.ego_x,b.pose.ego_x);
    out.pose.ego_y=mix(a.pose.ego_y,b.pose.ego_y);
    out.pose.ego_z=mix(a.pose.ego_z,b.pose.ego_z);
    out.pose.ego_yaw=a.pose.ego_yaw+f*std::remainder(b.pose.ego_yaw-a.pose.ego_yaw,float(2*CV_PI));
    if (b.pose.timestamp_ns>a.pose.timestamp_ns && b.pose.timestamp_ns-a.pose.timestamp_ns<=250000000)
        out.motion_ns=std::llround((double(f)-(f<.5f ? 0 : 1))*(b.pose.timestamp_ns-a.pose.timestamp_ns));
    out.sample_time=at;
    return out;
}

// Follow recent producer age with a bounded slew. Buffering one extra map
// to interpolate at 10 Hz would alone cost up to 100 ms.
struct DisplayLag {
    using D=RenderClock::duration;
    D lag{};
    D observe(D age, D ceiling) {
        using namespace std::chrono;
        const auto target=std::clamp<D>(age+milliseconds(14),std::min<D>(ceiling,milliseconds(65)),ceiling);
        if (lag==D{}) lag=target;
        else lag+=std::clamp<D>((target-lag)/4,-milliseconds(4),milliseconds(6));
        return lag;
    }
};

// Continue only the virtual camera anchor over a short interval. Geometry,
// track positions, snapshot times and all planning inputs remain unchanged.
inline bool coastCamera(Scene& out, const History& frames, RenderClock::time_point t) {
    if (frames.size()<2) return false;
    const auto& a=*frames[frames.size()-2];
    const auto& b=*frames.back();
    const auto dt=b.sample_time-a.sample_time;
    const auto ahead=t-b.sample_time;
    if (ahead<=RenderClock::duration::zero() || ahead>std::chrono::milliseconds(85) ||
        dt<std::chrono::milliseconds(35) || dt>std::chrono::milliseconds(160) ||
        a.reset_map || b.reset_map || a.pose.pose_source!=b.pose.pose_source ||
        b.pose.frame_id!=a.pose.frame_id+1 || out.upload_id!=b.upload_id) return false;
    const float sec=std::chrono::duration<float>(dt).count();
    const float dx=b.pose.ego_x-a.pose.ego_x,dy=b.pose.ego_y-a.pose.ego_y;
    const float yaw=std::remainder(b.pose.ego_yaw-a.pose.ego_yaw,float(2*CV_PI));
    if (!(std::hypot(dx,dy)<55*sec && std::abs(yaw)<1.5f*sec)) return false;
    const float f=std::min(1.f,std::chrono::duration<float>(ahead).count()/sec);
    out.pose.ego_x+=dx*f;
    out.pose.ego_y+=dy*f;
    out.pose.ego_yaw+=yaw*f;
    // The recording already has poses for the next exposure. Do not extrapolate
    // any sensor packet, detection, or planning state.
    out.motion_ns=std::chrono::duration_cast<std::chrono::nanoseconds>(std::min(ahead,dt)).count();
    return true;
}
} // namespace lidar_core::nodes::view
