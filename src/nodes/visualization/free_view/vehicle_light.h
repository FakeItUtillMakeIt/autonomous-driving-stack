#pragma once

#include "nodes/visualization/gaussian/camera_surface.h"
#include <opencv2/imgproc.hpp>

namespace lidar_core::nodes::view {

// A small, prefiltered light probe for the exterior model. Sample in world
// directions so a change of virtual camera rotates the reflection on the car.
class VehicleLight {
    struct Lens {
        cv::Matx33f rays;
        cv::Mat3b pixels;
    };
    std::vector<Lens> lenses;

public:
    explicit VehicleLight(const CameraSurfaces* s) {
        if (!s || s->sky.size()!=s->pixels.size()) return;
        for (size_t i=0;i<s->pixels.size();++i) {
            const auto& src=s->pixels[i];
            if (src.cols<4 || src.rows<4) continue;
            auto& lens=lenses.emplace_back();
            const cv::Size size(std::min(src.cols,128),std::min(src.rows,72));
            cv::resize(src,lens.pixels,size,0,0,cv::INTER_LINEAR);
            cv::GaussianBlur(lens.pixels,lens.pixels,{5,5},1.15);
            lens.rays=s->sky[i].rays;
            for (int j=0;j<3;++j) {
                lens.rays(0,j)*=float(size.width)/src.cols;
                lens.rays(1,j)*=float(size.height)/src.rows;
            }
        }
    }

    cv::Vec3f sample(cv::Vec3f dir,cv::Vec3f sky) const {
        cv::Vec3f sum{};
        float mass=0;
        for (const auto& lens:lenses) {
            const auto q=lens.rays*dir;
            if (!(q[2]>.1f)) continue;
            const auto& image=lens.pixels;
            const float x=q[0]/q[2]-.5f,y=q[1]/q[2]-.5f;
            const float edge=std::min({x,y,image.cols-1-x,image.rows-1-y});
            if (!(edge>0 && x<image.cols-1 && y<image.rows-1)) continue;
            const int i=int(x),j=int(y);
            const float a=x-i,b=y-j;
            using V=cv::Vec3f;
            const V c=((1-b)*((1-a)*V(image(j,i))+a*V(image(j,i+1)))+
                       b*((1-a)*V(image(j+1,i))+a*V(image(j+1,i+1))))/255.f;
            const float w=q[2]*q[2]*std::min(1.f,edge/5);
            sum+=c.mul(c)*w;
            mass+=w;
        }
        // Blend into the analytic hemisphere beyond the measured elevations.
        const float support=std::min(1.f,mass*2.5f);
        return sum*(support/std::max(mass,.001f))+sky*(1-support);
    }
};

} // namespace lidar_core::nodes::view
