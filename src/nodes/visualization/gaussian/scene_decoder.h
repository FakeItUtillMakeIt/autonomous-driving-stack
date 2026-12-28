#pragma once
#include "gaussian_head.h"
#include "decoder_cuda.h"
#include <cstring>

namespace lidar_core::nodes::view {
// Parameterization and ordering are shared with tools/visualization/train_scene.py.
class SceneDecoder {
    GaussianHead::Layer<12,12> encode;
    GaussianHead::Layer<40,32> fuse;
    GaussianHead::Layer<32,11> output;
public:
    explicit SceneDecoder(const nlohmann::json& model) {
        if (model.at("format")!="rv-multiview-v1" || model.at("layers").size()!=3)
            throw std::invalid_argument("Invalid scene decoder");
        const auto& layers=model.at("layers");
        encode.read(layers.at(0));
        fuse.read(layers.at(1));
        output.read(layers.at(2));
        const auto& check=model.at("check");
        const auto x=check.at("features").get<std::array<float,64>>();
        const auto expected=check.at("expected").get<std::array<float,11>>();
        const auto y=predict(x.data());
        for (int k=0;k<11;++k) if (!(std::abs(y[k]-expected[k])<.0001f))
            throw std::invalid_argument("C++ and PyTorch decoder outputs disagree");
    }
    std::array<float,11> predict(const float* features) const {
        float descriptor[40]{};
        std::copy_n(features,16,descriptor);
        int n=0;
        for (int k=0;k<4;++k) {
            const float* input=features+16+12*k;
            if (!input[11]) continue;
            ++n;
            auto f=encode(input);
            for (int j=0;j<12;++j) {
                descriptor[16+j]+=std::max(0.f,f[j]);
                descriptor[28+j]=std::max(descriptor[28+j],f[j]);
            }
        }
        for (int j=16;j<28;++j) descriptor[j]/=std::max(n,1);
        auto h=fuse(descriptor);
        for (auto& value:h) value=std::max(value,0.f);
        return output(h.data());
    }
    std::shared_ptr<DeviceDecoder> device() const {
        SceneWeights data{};
        std::memcpy(data.embed,encode.weight,sizeof(data.embed));
        std::memcpy(data.eb,encode.bias,sizeof(data.eb));
        std::memcpy(data.fuse,fuse.weight,sizeof(data.fuse));
        std::memcpy(data.fb,fuse.bias,sizeof(data.fb));
        std::memcpy(data.out,output.weight,sizeof(data.out));
        std::memcpy(data.ob,output.bias,sizeof(data.ob));
        return makeDeviceDecoder(data);
    }
    void apply(Splat& p,const float* x) const { apply(p,x,predict(x)); }
    static void apply(Splat& p,const float* x,const DecoderBatch::Result& y) {
        using V=cv::Vec3f;
        auto adjust=[&](int j){return std::tanh(y[j]);};
        if (!x[3]) {
            p.x+=.075f*adjust(0); p.y+=.075f*adjust(1); p.z+=.075f*adjust(2);
        }
        V n(x+12);
        V u=cv::normalize(n.cross(std::abs(n[2])<.9f?V(0,0,1):V(1,0,0)));
        n=cv::normalize(n+.35f*(u*adjust(3)+n.cross(u)*adjust(4)));
        p.nx=cvRound(n[0]*127); p.ny=cvRound(n[1]*127); p.nz=cvRound(n[2]*127);
        p.radius*=1+.45f*adjust(5);
        p.normal_scale=std::clamp(x[15]+.22f*adjust(6),.06f,.9f);
        p.opacity=cv::saturate_cast<uchar>(255.f/(1+std::exp(-y[7]-1)));
        p.r=cv::saturate_cast<uchar>(p.r+40.8f*adjust(8));
        p.g=cv::saturate_cast<uchar>(p.g+40.8f*adjust(9));
        p.b=cv::saturate_cast<uchar>(p.b+40.8f*adjust(10));
    }
};
} // namespace lidar_core::nodes::view
