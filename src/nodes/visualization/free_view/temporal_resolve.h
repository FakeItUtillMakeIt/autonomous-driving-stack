#pragma once
#include "raster.h"
#include "vehicle_asset.h"
#include <opencv2/core.hpp>

namespace lidar_core::nodes::view {
// Per output stream. History is captured before overlays, sharpening and ego.
struct TemporalResolve {
    VehicleMotion wheels;
    std::shared_ptr<VehicleDevice> vehicle;
    MeshView old{};
    cv::Mat3b rgb;
    cv::Mat1f z;
    uint64_t id=0;
    int source=-1;
    std::shared_ptr<TemporalDevice> device;
    std::shared_ptr<DisplayDevice> resident;
    void resolve(const MeshView& view, cv::Mat& color, const cv::Mat1f& depth,
                 const cv::Mat1f& mask, uint64_t frame, int src, bool guarded=false, bool gpu=false) {
        using V=cv::Vec3f;
        CV_Assert(!color.empty() && color.type()==CV_8UC3 && depth.size()==color.size() &&
                  (mask.empty() || mask.size()==color.size()));
        const V movement=V(view.eye)-V(old.eye);
        const bool offload=gpu && guarded && color.isContinuous() && depth.isContinuous() &&
            (mask.empty() || mask.isContinuous()) && color.cols==view.width && color.rows==view.height;
        const bool valid=frame>=id && frame-id<=1 && src==source && movement.dot(movement)<9 &&
            V(view.axes+6).dot(V(old.axes+6))>.97f && old.focal>0 && view.focal>0;
        const bool blend=valid && (offload ? device && old.width==view.width && old.height==view.height :
                                            !rgb.empty() && rgb.size()==color.size());
        if (!offload) device.reset();
        TemporalWarp warp{};
        if (blend) {
            const cv::Matx33f prev(old.axes);
            const V t=prev*movement;
            const V dx=(prev*V(view.axes))*(1/view.focal);
            const V dy=(prev*V(view.axes+3))*(-1/view.focal);
            const float cx=(color.cols-1)*.5f,cy=(color.rows-1)*.5f;
            const V first=prev*V(view.axes+6)-dx*cx-dy*cy;
            if (offload) {
                std::copy_n(t.val,3,warp.t);
                std::copy_n(first.val,3,warp.first);
                std::copy_n(dx.val,3,warp.dx);
                std::copy_n(dy.val,3,warp.dy);
                warp.focal=old.focal;
            } else cv::parallel_for_(cv::Range(0,color.rows),[&](cv::Range range) {
                for (int y=range.start;y<range.end;++y) {
                    auto* row=color.ptr<cv::Vec3b>(y);
                    V ray=first+dy*y;
                    for (int x=0;x<color.cols;++x,ray+=dx) {
                        const float d=depth(y,x);
                        if (!(d>1 && d<60) || (!mask.empty() && mask(y,x)<1.e20f)) continue;
                        const V p=t+ray*d;
                        if (p[2]<1) continue;
                        const float s=old.focal/p[2];
                        const int u=cvRound(cx+s*p[0]),v=cvRound(cy-s*p[1]);
                        if (unsigned(u)>=unsigned(z.cols) || unsigned(v)>=unsigned(z.rows) ||
                            std::abs(z(v,u)-p[2])>.07f+.012f*d) continue;
                        const V diff=V(rgb(v,u))-V(row[x]);
                        // Soft colour rejection, including untracked motion and lighting changes.
                        float w=.40f*std::max(0.f,1-diff.dot(diff)/3800.f);
                        if (guarded && frame!=id && u>0 && v>0 && u+1<z.cols && v+1<z.rows) {
                            // Preserve a colour edge when its supporting surface
                            // has moved out of view. Never raise the history
                            // weight across depth breaks or strong RGB changes.
                            const float band=.12f+.02f*d;
                            const float h=z(v,u);
                            const bool flat=std::abs(z(v-1,u)-h)<band && std::abs(z(v+1,u)-h)<band &&
                                            std::abs(z(v,u-1)-h)<band && std::abs(z(v,u+1)-h)<band;
                            w=flat ? .55f*std::max(0.f,1-diff.dot(diff)/5100.f) : w*.5f;
                        }
                        if (w>0) row[x]=V(row[x])+diff*w;
                    }
                }
            },4);
        }
        if (offload) {
            rgb.release();
            z.release();
            if (!device) device=makeTemporalDevice();
            if (!device->run(view.width,view.height,warp,blend,frame!=id,color.data,
                             depth.ptr<float>(),mask.empty()?nullptr:mask.ptr<float>()))
                throw std::runtime_error("CUDA temporal resolve failed");
        } else {
            color.copyTo(rgb);
            depth.copyTo(z);
            if (!mask.empty()) z.setTo(1.e30f,mask<1.e20f);
        }
        old=view;
        id=frame;
        source=src;
    }
};
}  // namespace lidar_core::nodes::view
