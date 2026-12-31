#pragma once
#include "raster.h"
#include <string>
#include <vector>

namespace lidar_core::nodes::view {

struct NativeCamera {
    float color_gain[3]{1,1,1};
    float rays[9]{}, eye[3]{}, gain=1;
    const unsigned char* bgr=nullptr;
    const GridVertex* grid=nullptr;
};

struct LiveTrack {
    float x,y,z;
    int category,id;
};

struct ActorShift {
    float x=0,y=0,z=0;
    int track=-1;
};

struct LiveActors {
    std::vector<ActorShift> shifts;
    std::vector<Splat> samples;
};

struct NativeRefinement {
    const LiveActors* live=nullptr;
    const std::vector<Splat>* measured=nullptr;
    int64_t motion_ns=0;
    int quality=73;
    bool temporal=false,reset=false;
    int pose_source=0;
    uint64_t upload_id=0;
    int cameras=0, grid_width=0, grid_height=0;
    float ground_height=0;
    NativeCamera views[6]{};
    // Homography from normalized image rays to (road texel u, v, 1) / camera Z.
    float inverse[9]{};
    const unsigned char* road=nullptr; // packed BGR + validity, host memory
    int width=0,height=0;
    // Optional near-plane fade of static scenery in the external follow camera.
    float static_clearance=0;
};

// Immutable scene parameters and a reusable CUDA workspace shared by camera copies.
class NativeScene {
public:
    virtual bool hasTimedExposure() const { return false; }
    virtual std::vector<ActorShift> match(uint64_t frame,uint64_t stamp,
                                          const std::vector<LiveTrack>& observations) const = 0;
    virtual ~NativeScene() = default;
    // With a backdrop, BGR and depth initially contain the online scene.
    // Optional residual transmittance in [0,255] for far-field camera compositing.
    virtual void render(const MeshView& camera, uint64_t frame, uint64_t timestamp,
                        unsigned char* bgr, float* depth, bool backdrop,
                        unsigned char* transmittance=nullptr,
                        const NativeRefinement* refinement=nullptr) = 0;
};

struct NativeOptions {
    std::string environment,motion;
    unsigned static_budget=0;
    bool live=false, texture_history=false;
    std::string vehicle_textures,static_textures;
};

std::shared_ptr<NativeScene> loadNativeScene(const std::string& path,const NativeOptions& options={});

} // namespace lidar_core::nodes::view
