#pragma once
#include "camera_surface.h"
#include "texture_atlas.h"
#include <atomic>
#include <opencv2/imgproc.hpp>

namespace lidar_core::nodes::view {
// The cache holds immutable observations, never rendered frames or borrowed RGB buffers.
class ViewHistory {
    std::deque<std::vector<std::shared_ptr<const TextureFrame>>> frames_;
    core::EgoPosePacket last_;
    TextureAtlas atlas_;
    float ambient_=0;
    // A median over equal-sized samples in each lens resists direct
    // headlights and isolated dark cameras. Filter once per input, never
    // per render tick. Only the synthetic car uses this irradiance scale.
    float ambient(const std::vector<cv::Mat3b>& images) {
        if (images.size()!=6) return 1;
        int hist[256]{};
        constexpr int nx=16,ny=9;
        for (const auto& image:images) {
            if (image.empty()) return 1;
            for (int y=0;y<ny;++y) for (int x=0;x<nx;++x) {
                const auto c=image((2*y+1)*image.rows/(2*ny),(2*x+1)*image.cols/(2*nx));
                ++hist[(29*c[0]+150*c[1]+77*c[2])>>8];
            }
        }
        int i=0,n=3*nx*ny;
        while (i<255 && (n-=hist[i])>0) ++i;
        const float scale=std::clamp(.27f+.0115f*i,.4f,1.f);
        const float power=scale*scale;
        ambient_=ambient_>0 ? ambient_+.16f*(power-ambient_) : power;
        return ambient_;
    }
public:
    const TextureAtlas& atlas() const { return atlas_; }
    void update(CameraSurfaces& out,const core::EgoPosePacket& pose,
                const std::vector<core::CameraColorObservation>& cams,bool lighting_only=false) {
        out.candidates.clear();
        out.atlas.reset();
        if (pose.reset_map || !pose.valid || pose.degraded || !last_.valid ||
            pose.source!=last_.source || pose.frame_id!=last_.frame_id+1 ||
            pose.timestamp_ns<=last_.timestamp_ns || pose.timestamp_ns-last_.timestamp_ns>750000000 ||
            cams.size()!=out.grids.size()) {
            frames_.clear();
            atlas_={};
            ambient_=0;
        }
        last_=pose;
        if (!pose.valid || pose.degraded || cams.empty() || cams.size()!=out.grids.size()) return;
        if (out.version>=59) out.ego_light=ambient(out.pixels);
        if (lighting_only) return;
        while (!frames_.empty() && pose.timestamp_ns-frames_.front().front()->timestamp>2000000000ULL)
            frames_.pop_front();
        for (const auto& f:frames_) for (const auto& cam:f)
            if (cam->grid.size()==size_t(out.width)*out.height) out.candidates.push_back(cam);
        const auto& t=pose.transform;
        const cv::Matx33f rot(t[0],t[1],t[2],t[4],t[5],t[6],t[8],t[9],t[10]);
        const cv::Vec3f origin(t[3],t[7],t[11]);
        std::vector<std::shared_ptr<TextureFrame>> next;
        static std::atomic<uint64_t> serial{1};
        for (size_t k=0;k<cams.size();++k) {
            const cv::Matx34f p(cams[k].projection.data());
            auto frame=std::make_shared<TextureFrame>();
            frame->uid=serial.fetch_add(1,std::memory_order_relaxed);
            frame->timestamp=pose.timestamp_ns;
            frame->eye=origin-rot*(p.get_minor<3,3>(0,0).inv()*cv::Vec3f(p(0,3),p(1,3),p(2,3)));
            frame->forward=rot*cv::normalize(cv::Vec3f(p(2,0),p(2,1),p(2,2)));
            if (out.version>=41) frame->project_rays=p.get_minor<3,3>(0,0)*rot.t();
            frame->grid=out.grids[k];
            if (out.version>=24) for (auto& v:frame->grid)
                if (v.kind==SurfaceVertex::Traffic) v.camera_z=0;
            if (!out.pixels.empty()) frame->pixels=out.pixels[k];
            // Erase the source silhouette including the background seen through its depth cracks.
            for (const auto& box:out.occluders) {
                cv::Rect bounds;
                for (auto corner:box.corners) {
                    auto q=rot.t()*(corner-origin);
                    auto uv=p*cv::Vec4f(q[0],q[1],q[2],1);
                    if (uv[2]<.15f) continue;
                    bounds|=cv::Rect(cvRound(uv[0]/(4*uv[2]))-3,cvRound(uv[1]/(4*uv[2]))-3,7,7);
                }
                bounds&=cv::Rect(0,0,out.width,out.height);
                for (int y=bounds.y;y<bounds.br().y;++y)
                    for (int x=bounds.x;x<bounds.br().x;++x) frame->grid[y*out.width+x].camera_z=0;
            }
            next.push_back(std::move(frame));
        }
        if (out.version>=33)
            atlas_.update(out,next,cams,rot,origin,pose.timestamp_ns,serial.fetch_add(1,std::memory_order_relaxed));
        frames_.emplace_back(next.begin(),next.end());
        while (frames_.size()>16) frames_.pop_front();
    }
};
} // namespace lidar_core::nodes::view
