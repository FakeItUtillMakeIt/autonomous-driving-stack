#pragma once

#include "lidar_core/messages/temporal_map_types.hpp"
#include <opencv2/core.hpp>
#include <deque>
#include "splat.h"
#include <memory>
#include <future>

namespace lidar_core::nodes::view {

// Parallelize independent cameras even if OpenCV is already using its
// process-wide parallel region for a simultaneous display frame.
template<class F> void cameraBatch(int count, bool concurrent, F task) {
    if (!concurrent || count<3) {
        cv::parallel_for_(cv::Range(0,count),task,3);
        return;
    }
    const int jobs=std::min(6,count);
    std::vector<std::future<void>> threads;
    auto run=[&](int k){ task(cv::Range(count*k/jobs,count*(k+1)/jobs)); };
    for (int k=1;k<jobs;++k) threads.emplace_back(std::async(std::launch::async,run,k));
    run(0);
    for (auto& f:threads) f.get();
}

inline bool isVehicleReturn(float x,float y,float z,float height) {
    return std::abs(x)<2.35f && std::abs(y)<1.05f && z>.5f-height;
}

// Current-frame imagery only. Inferred geometry must never enter GaussianMap.
struct SurfaceVertex {
    cv::Vec3f world;
    float camera_z;
    cv::Vec3b bgr;
    enum Class : unsigned char { Default, Ground, Smooth, Discontinuity, Distant, Foliage, Thin, Structure, Traffic, Sky, Curb };
    unsigned char kind=Default;
};

using Surface = std::vector<SurfaceVertex>;
struct TextureFrame {
    cv::Vec3f eye,forward;
    cv::Matx33f project_rays=cv::Matx33f::zeros();
    uint64_t timestamp=0,uid=0;
    Surface grid;
    cv::Mat3b pixels;
};
struct CameraSurfaces {
    bool tiled=false;
    bool temporal_covariance=false;
    struct DepthStats {
        size_t live=0,temporal=0,filled=0,cross_view=0,rejected=0;
    };
    DepthStats depth_stats;
    int version=10;
    float ego_light=1;
    struct SkyView {
        cv::Matx33f rays;
        cv::Mat1b mask;
        cv::Vec3f eye{};  // World-space camera centre at exposure time.
    };
    std::vector<SkyView> sky;
    std::array<size_t,11> segment(const core::OccupancyPacket& grid, const core::Transform4f& pose,
                                   const std::vector<core::CameraColorObservation>& cams);
    std::vector<std::shared_ptr<const TextureFrame>> candidates;
    std::shared_ptr<const TextureFrame> atlas;
    std::vector<const TextureFrame*> select(cv::Vec3f eye,cv::Vec3f forward) const;
    int width=0, height=0;
    cv::Vec3f plane;
    cv::Matx43f road_to_world;
    cv::Mat4b road;
    std::vector<Surface> grids;
    std::vector<cv::Mat3b> pixels;
    Surface background;
    bool reality=false;
    bool layered=false;
    // Sparse RGB-D observations in world space. Never use synthesized pixels as history.
    std::vector<std::shared_ptr<const Surface>> keyframes;
    // World-space corners of live tracked objects, independent of overlay visibility.
    struct VehicleSample {
        cv::Vec3f world;
        cv::Vec3b bgr;
        float weight;
    };
    struct Occluder {
        core::Detection box;
        std::array<cv::Vec3f,8> corners;
        std::vector<VehicleSample> texture;
        std::vector<Splat> model;
    };
    std::vector<Occluder> occluders;
    void setOccluders(const core::Transform4f& pose, const std::vector<core::Detection>& boxes);
};

class BackgroundMemory {
public:
    void update(CameraSurfaces& out,const core::EgoPosePacket& pose,
                const std::vector<core::Detection>& boxes);
private:
    Surface previous_;
    std::deque<std::pair<uint64_t,std::shared_ptr<const Surface>>> history_;
    core::EgoPosePacket last_;
};

class RoadMemory {
public:
    void update(CameraSurfaces& surfaces, const core::Transform4f& pose,
                const std::vector<core::CameraColorObservation>& cameras,
                uint64_t frame, int history);
private:
    cv::Mat4f previous_;
    cv::Matx34f from_world_;
    uint64_t last_=0;
};

CameraSurfaces buildSurfaces(const std::vector<core::CameraColorObservation>& cameras,
    const std::vector<core::PointXYZI>& cloud, const core::Transform4f& pose,
    const cv::Mat& depth_cm, float sensor_height, bool reality=false,int version=10,
    const std::vector<core::PointXYZI>& prior={},const std::vector<core::Detection>& boxes={});

} // namespace lidar_core::nodes::view
