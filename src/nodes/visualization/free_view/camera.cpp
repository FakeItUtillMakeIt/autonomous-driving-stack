#include "camera.h"
#include "native_scene.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace lidar_core::nodes::view {
namespace {
constexpr float rad = CV_PI / 180;
float setting(const nlohmann::json& j, const char* key, float fallback, float lo, float hi) {
    const float x = j.value(key, fallback);
    if (!std::isfinite(x) || x < lo || x > hi) throw std::invalid_argument(key);
    return x;
}
}

Camera::Camera(const nlohmann::json& j) {
    camera_dump=j.value("view3d_camera_dump","");
    neural_layers=j.value("view3d_neural_layers","");
    const auto scene=j.value("view3d_gaussian_scene",std::string{});
    const auto bg=j.value("view3d_gaussian_background","distant");
    if (bg=="online") background=Background::Online;
    else if (bg=="black") background=Background::Black;
    else if (bg!="distant") throw std::invalid_argument("unknown Gaussian background");
    if (!scene.empty() && (!neural_layers.empty() || j.value("view3d_device","auto")=="cpu" ||
                           j.value("view3d_renderer","raycast")!="gaussian"))
        throw std::invalid_argument("native scene requires CUDA Gaussian rendering without precomputed layers");
    if (j.contains("view3d_gaussian_quality") && !j.at("view3d_gaussian_quality").is_number_integer())
        throw std::invalid_argument("view3d_gaussian_quality expects an integer");
    gaussian_quality=j.value("view3d_gaussian_quality",73);
    if (gaussian_quality<73 || gaussian_quality>79)
        throw std::invalid_argument("view3d_gaussian_quality expects 73..79");
    gaussian_refine=j.value("view3d_gaussian_refine",false) || j.contains("view3d_gaussian_quality");
    if (gaussian_refine && (scene.empty() || background!=Background::Distant))
        throw std::invalid_argument("Gaussian refinement requires an RVGS scene with distant background");
    virtual_view=j.value("view3d_virtual",false);
    if (virtual_view && (!camera_dump.empty() || !neural_layers.empty()))
        throw std::invalid_argument("virtual mode cannot export or composite neural layers");
    if ((!camera_dump.empty() || !neural_layers.empty()) &&
        (j.value("view3d_render_hz",0.)!=0 || j.value("view3d_interactive",false) ||
         j.value("view3d_environment_height",0)!=0 || j.value("view3d_supersample",1)!=1))
        throw std::invalid_argument("neural comparison requires matched native replay");
    if (j.value("view3d_perception",false)) layers=Layers::All;
    if (j.value("view3d_path_only",false)) layers=Layers::Path;
    vehicle=VehicleAsset::load(j.value("view3d_vehicle_asset",std::string{}));
    taa=j.value("view3d_taa",gaussian_quality>=78);
    show_inset=j.value("view3d_show_inset",true);
    ego_vehicle = j.value("view3d_ego_vehicle",false);
    ego_lighting = j.value("view3d_ego_lighting",false);
    if (ego_lighting && (!ego_vehicle || !vehicle || !gaussian_refine))
        throw std::invalid_argument("Ego lighting requires a visible vehicle asset and native refinement");
    lens.width = j.value("render3d_width", 960);
    lens.height = j.value("render3d_height", 540);
    if (lens.width < 8 || lens.height < 8 || lens.width > 4096 || lens.height > 4096)
        throw std::invalid_argument("invalid render size");
    supersample = j.value("view3d_supersample",1);
    if (supersample<1 || supersample>2 || std::max(lens.width,lens.height)*supersample>4096)
        throw std::invalid_argument("invalid view3d_supersample or supersampled size");
    environment_height=j.value("view3d_environment_height",0);
    if (environment_height && (environment_height<128 || environment_height>lens.height ||
        supersample!=1 || int64_t(lens.width)*environment_height/lens.height<8))
        throw std::invalid_argument("invalid environment resolution");
    lens.fov_deg = setting(j, "view3d_fov", 58, 6, 119);
    lens.max_distance = setting(j, "view3d_max_distance", 100, 1, 10000);
    distance = setting(j, "view3d_distance", distance, 1, 500);
    azimuth = setting(j, "view3d_azimuth", azimuth, -3600, 3600);
    elevation = setting(j, "view3d_elevation", elevation, -89, 90);
    speed = setting(j, "view3d_orbit_dps", speed, -360, 360);
    orbit_clearance = setting(j, "view3d_orbit_clearance", 0, 0, 8);
    if (orbit_clearance && !gaussian_refine)
        throw std::invalid_argument("Orbit clearance requires native Gaussian refinement");
    if (j.contains("view3d_target")) {
        const auto& a = j.at("view3d_target");
        if (!a.is_array() || a.size()!=3) throw std::invalid_argument("view3d_target");
        for (int i=0; i<3; ++i) {
            target[i] = a.at(i).get<float>();
            if (!std::isfinite(target[i])) throw std::invalid_argument("view3d_target");
        }
    }
    const auto mode = j.value("view3d_mode", "follow");
    if (mode == "top") elevation = 90;
    else if (mode != "follow" && mode != "orbit" && mode != "world")
        throw std::invalid_argument("unknown view3d_mode");
    follow = j.value("view3d_follow_ego", mode!="world");
    rotating = j.value("view3d_auto_rotate", mode=="orbit");
    NativeOptions options;
    incremental=j.value("view3d_incremental_splats",false);
    if(incremental && (!gaussian_refine || !j.value("view3d_local_map",false) ||
                       j.value("view3d_measured_only",false)))
        throw std::invalid_argument("Incremental RVGS requires rolling geometry and native refinement");
    options.live=live_actors=j.value("view3d_live_actors",false);
    if(live_actors && (!gaussian_refine || gaussian_quality<76))
        throw std::invalid_argument("Live actors require native quality >= 76");
    options.texture_history=j.value("view3d_texture_history",false);
    if(options.texture_history && (!gaussian_refine || gaussian_quality<79))
        throw std::invalid_argument("Texture history requires native quality 79");
    options.static_budget=j.value("view3d_static_budget",0u);
    if (options.static_budget && scene.empty()) throw std::invalid_argument("Paging requires RVGS");
    options.vehicle_textures=j.value("view3d_vehicle_textures","");
    if(!options.vehicle_textures.empty() && (!gaussian_refine || gaussian_quality!=79))
        throw std::invalid_argument("Vehicle textures require native quality 79");
    options.static_textures=j.value("view3d_static_textures","");
    if(!options.static_textures.empty() && (!gaussian_refine || gaussian_quality!=79))
        throw std::invalid_argument("Static textures require native quality 79");
    options.motion=j.value("view3d_articulation_file","");
    if (!options.motion.empty() && !gaussian_refine)
        throw std::invalid_argument("Articulation requires native refinement");
    options.environment=j.value("view3d_environment_file","");
    if (!options.environment.empty() && (!gaussian_refine || gaussian_quality<76))
        throw std::invalid_argument("Learned environment requires native quality >= 76");
    if (!scene.empty()) native_scene=loadNativeScene(scene,options);
}

void Camera::rotate(float dx, float dy) {
    azimuth = std::remainder(azimuth + dx, 360.f);
    elevation = std::clamp(elevation + dy, -89.f, 90.f);
}

void Camera::zoom(float steps) {
    distance = std::clamp(distance * std::pow(1.12f, -steps), 1.f, 500.f);
}

void Camera::move(float forward, float right, float up) {
    const float c = std::cos(rad*azimuth), s = std::sin(rad*azimuth);
    target += cv::Vec3f(-forward*c - right*s, -forward*s + right*c, up);
}

void Camera::advance(double seconds) {
    if (rotating && std::isfinite(seconds)) rotate(std::fmod(seconds*speed, 360.), 0);
}

void Camera::key(int k) {
    const float d = distance * .06f;
    switch (k) {
        case 'v': virtual_view=!virtual_view; break;
        case 'p': {
            auto& active=virtual_view ? virtual_layers : layers;
            active=active==Layers::All ? Layers::Path :
                   active==Layers::Path ? Layers::Off : Layers::All;
            break;
        }
        case 'w': move(d,0,0); break;
        case 's': move(-d,0,0); break;
        case 'a': move(0,-d,0); break;
        case 'd': move(0,d,0); break;
        case 'q': move(0,0,-d); break;
        case 'e': move(0,0,d); break;
        case 'o': rotating = !rotating; break;
        case 't': elevation = 90; azimuth = 180; rotating = false; break;
        case 'f': follow = true; rotating = false; target = {0,0,-1.25f};
                  azimuth = 180; elevation = 30; break;
    }
}

Render3DConfig Camera::world(const core::TemporalOccupancyPacket& p) const {
    auto out = lens;
    cv::Vec3f center = target;
    float a = rad*azimuth;
    if (follow) {
        const float c = std::cos(p.ego_yaw), s = std::sin(p.ego_yaw);
        center = {p.ego_x+c*target[0]-s*target[1], p.ego_y+s*target[0]+c*target[1],
                  p.ego_z+target[2]};
        a += p.ego_yaw;
    }
    // Stay just off the pole so the ray caster retains a well-defined right vector.
    const float e = rad * std::min(89.99f, elevation);
    const auto eye = center + distance * cv::Vec3f(std::cos(a)*std::cos(e),
                        std::sin(a)*std::cos(e), std::sin(e));
    for (int i=0; i<3; ++i) {
        out.view_pos[i] = eye[i];
        out.view_target[i] = center[i];
    }
    return out;
}

} // namespace lidar_core::nodes::view
