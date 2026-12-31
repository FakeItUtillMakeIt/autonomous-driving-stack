#pragma once

#include "camera.h"
#include "navigation_overlay.h"
#include <array>
#include <memory>
#include "nodes/visualization/gaussian/gaussian_packet.h"

namespace lidar_core::nodes::view {

std::array<float,6> nativeExposure(const CameraSurfaces& s);
Points occupancySurface(const core::OccupancyPacket& grid);
std::shared_ptr<const Points> surfacePoints(const core::TemporalOccupancySnapshot& s);

struct NeuralStats { int filled=0, stabilized=0; };
NeuralStats blendNeuralLayer(const cv::Mat& rgba,const cv::Mat& z,const cv::Mat1f& tracks,
                             cv::Mat& image,cv::Mat1f& depth);

struct TemporalResolve;
struct LiveActors;
struct Scene {
    core::TemporalOccupancyPacket pose;
    std::shared_ptr<const Points> points,measured;
    std::shared_ptr<const Points> dense;
    std::shared_ptr<const Points> reference;
    std::shared_ptr<const Perception> perception;
    std::shared_ptr<const LiveActors> actors;
    std::shared_ptr<const CameraSurfaces> surfaces;
    std::chrono::steady_clock::time_point sample_time{};
    // Display time relative to the selected sensor snapshot. Only RVGS instances use this.
    int64_t motion_ns=0;
    // These belong to the selected geometry, even when sample_time is interpolated.
    std::chrono::steady_clock::time_point dispatch_time{},build_start{},queued{};
    std::vector<core::TextureViews> texture_tiles;
    cv::Mat inset;
    bool reset_map=false;
    std::shared_ptr<const NavigationOverlay> navigation;
    float simulation_time = -1;
    // Only immutable snapshots in the render queue can reuse device geometry.
    std::uint64_t upload_id=0;
    cv::Mat render(const Camera& camera, bool gpu, TemporalResolve* history=nullptr) const;
};

} // namespace lidar_core::nodes::view
