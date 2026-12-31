#pragma once

#include "camera.h"
#include "temporal_resolve.h"
#include "raster.h"
#include "nodes/visualization/gaussian/camera_surface.h"

namespace lidar_core::nodes::view {

class NavigationOverlay;

// Lit ego body in the output lens. The contact shadow and visibility
// still require the final scene depth and are applied during composition.
struct VehicleLayer {
    cv::Mat3b color;
    cv::Mat1f z;
    cv::Mat1b coverage;
    cv::Point origin;
};
VehicleLayer prepareVehicle(const Render3DConfig& view,const core::TemporalOccupancyPacket& pose,
                            float height,const VehicleAsset& asset,VehicleMotion motion,float ambient=1,
                            const CameraSurfaces* lighting=nullptr,VehicleDevice* device=nullptr);

float textureScore(const core::TextureKeyframe& frame, const cv::Vec3f& eye);

MeshView meshView(const Render3DConfig& view);

cv::Mat1f renderResident(const Render3DConfig& view,const CameraSurfaces& s,DisplayBatch& batch,
                    cv::Mat& img,cv::Mat1f& depth,TemporalResolve& history);

void composite(const Render3DConfig& view, const core::TemporalOccupancyPacket& pose,
               const CameraSurfaces* surfaces, bool vehicle, cv::Mat1b from_map, cv::Mat& img, cv::Mat1f& depth,
               const Perception* perception, Layers layers,
               const std::vector<core::TextureViews>& tiles = {},
               const NavigationOverlay* navigation = nullptr, float time = -1, TemporalResolve* history=nullptr,
               const VehicleAsset* asset=nullptr, VehicleMotion wheels={},
               const Render3DConfig* output=nullptr, bool gpu=false, bool resolved=false,
               const VehicleLayer* body=nullptr);

} // namespace lidar_core::nodes::view
