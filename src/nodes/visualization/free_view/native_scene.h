#pragma once
#include "raster.h"
#include <string>

namespace lidar_core::nodes::view {

// Immutable scene parameters and a reusable CUDA workspace shared by camera copies.
class NativeScene {
public:
    virtual ~NativeScene() = default;
    // With a backdrop, BGR and depth initially contain the online scene.
    // Optional residual transmittance in [0,255] for far-field camera compositing.
    virtual void render(const MeshView& camera, uint64_t frame, uint64_t timestamp,
                        unsigned char* bgr, float* depth, bool backdrop,
                        unsigned char* transmittance=nullptr) = 0;
};

std::shared_ptr<NativeScene> loadNativeScene(const std::string& path);

} // namespace lidar_core::nodes::view
