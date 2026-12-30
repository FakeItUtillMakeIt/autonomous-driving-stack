#pragma once
#include "raster.h"
#include <string>

namespace lidar_core::nodes::view {

struct NativeRefinement {
    int64_t motion_ns=0;
    // Homography from normalized image rays to (road texel u, v, 1) / camera Z.
    float inverse[9]{};
    const unsigned char* road=nullptr; // packed BGR + validity, host memory
    int width=0,height=0;
};

// Immutable scene parameters and a reusable CUDA workspace shared by camera copies.
class NativeScene {
public:
    virtual ~NativeScene() = default;
    // With a backdrop, BGR and depth initially contain the online scene.
    // Optional residual transmittance in [0,255] for far-field camera compositing.
    virtual void render(const MeshView& camera, uint64_t frame, uint64_t timestamp,
                        unsigned char* bgr, float* depth, bool backdrop,
                        unsigned char* transmittance=nullptr,
                        const NativeRefinement* refinement=nullptr) = 0;
};

std::shared_ptr<NativeScene> loadNativeScene(const std::string& path);

} // namespace lidar_core::nodes::view
