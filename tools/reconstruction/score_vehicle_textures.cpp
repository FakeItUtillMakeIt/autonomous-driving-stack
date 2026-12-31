// Python scoring bridge. The held photographs never enter FreeView.
#include "nodes/visualization/free_view/native_scene.h"
#include <algorithm>
#include <iostream>

using namespace lidar_core::nodes::view;
static std::shared_ptr<NativeScene> scenes[2];

extern "C" int load_pair(const char* reference, const char* model, const char* atlas, int surfaces,
                         const char* reference_atlas) {
    try {
        NativeOptions options;
        if (reference_atlas) options.vehicle_textures = reference_atlas;
        scenes[0] = loadNativeScene(reference, options);
        if (surfaces) options.static_textures = atlas;
        else options.vehicle_textures = atlas;
        scenes[1] = loadNativeScene(model, options);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return -1;
    }
}

extern "C" int render_pair(int width, int height, float focal, const float* eye, const float* axes,
                           int frame, uint64_t stamp, int64_t offset, unsigned char* bgr) {
    try {
        MeshView camera{};
        camera.width = width;
        camera.height = height;
        camera.focal = focal;
        camera.far_plane = 100;
        std::copy_n(eye, 3, camera.eye);
        std::copy_n(axes, 9, camera.axes);
        NativeRefinement ref{};
        ref.motion_ns = offset;
        ref.quality = 79;
        std::vector<float> depth(width * height);
        for (const auto& scene : scenes) {
            scene->render(camera, frame, stamp, bgr, depth.data(), false, nullptr, &ref);
            bgr += 3 * depth.size();
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return -1;
    }
}
