#pragma once
#include "camera_surface.h"
#include "decoder_cuda.h"
#include <algorithm>
#include <array>

namespace lidar_core::nodes::view {

// Per-camera adaptation of the image-supervised Gaussian decoder. Estimate
// a radiance residual and a visibility confidence. The training target for
// a splat issued at t is a real, depth-checked camera cell at t+1. Only
// previously issued splats participate, never framebuffer/inpainted pixels.
class OnlineRadiance {
    using V=cv::Vec3f;
    using Feature=cv::Vec<float,12>;
    using Hidden=cv::Vec<float,8>;
    using Output=cv::Vec4f;
    struct Query {
        V world,raw,base,prediction;
        Feature x;
        bool anchored;
    };
    std::vector<Query> pending_;
    struct Weights {
        cv::Matx<float,8,12> first=cv::Matx<float,8,12>::zeros();
        cv::Matx<float,4,8> last=cv::Matx<float,4,8>::zeros();
        Hidden uncertainty{};
    } weights_;
    int trained_=0,depth_trained_=0;
    static constexpr int capacity=768;

    Hidden encode(const Feature& x) const {
        Hidden h=weights_.first*x;
        for (float& value:h.val) value=std::clamp(value,0.f,2.f);
        return h;
    }
    // Small, bounded minibatch SGD step. Scale the response in units of
    // 12 digital levels. Output 3 learns the mean absolute RGB residual.
    // V5.7 shares the hidden layer with a fifth output. Its target is
    // normalized absolute error against a fresh, raw LiDAR hit. A missing
    // hit contributes no depth loss, even when monocular depth is available.
    void learn(const Query& q,V target,Weights& gradient,float depth_error) const {
        const auto h=encode(q.x);
        const auto y=weights_.last*h;
        const V d=(target-q.base)*(1.f/12);
        Output error(d[0]-y[0],d[1]-y[1],d[2]-y[2],
                     (std::abs(d[0])+std::abs(d[1])+std::abs(d[2]))/3-y[3]);
        for (float& v:error.val) v=std::clamp(v,-1.f,1.f);
        const float dz=depth_error>=0 ?
            std::clamp(depth_error-weights_.uncertainty.dot(h),-1.f,1.f) : 0.f;
        for (int j=0;j<8;++j) {
            gradient.uncertainty[j]+=dz*h[j];
            float back=.5f*dz*weights_.uncertainty[j];
            for (int k=0;k<4;++k) {
                gradient.last(k,j)+=error[k]*h[j];
                back+=error[k]*weights_.last(k,j);
            }
            if (h[j]>0 && h[j]<2)
                for (int i=0;i<12;++i) gradient.first(j,i)+=back*q.x[i];
        }
    }

public:
    struct Stats {
        int pairs=0,adapted=0,depth_pairs=0,tightened=0,anchors=0;
        double before=0,after=0;
    } stats;
    OnlineRadiance() {
        // Start at identity. Paired units respond to positive and negative
        // RGB discrepancies while both layers remain trainable.
        for (int j=0;j<8;++j) {
            weights_.first(j,11)=.32f;
            weights_.first(j,j%4)=j<4?.8f:-.8f;
            weights_.first(j,4+j%7)=.18f;
        }
        pending_.reserve(capacity);
    }

    template<class Excluded>
    void observe(const Surface& grid,int w,int h,const cv::Matx34f& camera,Excluded excluded,
                 const cv::Mat1f& raw_z={}) {
        CV_Assert(raw_z.empty() || (raw_z.cols==w && raw_z.rows==h));
        stats={};
        Weights gradient;
        for (const auto& sample:pending_) {
            const auto& a=sample.world;
            const auto p=camera*cv::Vec4f(a[0],a[1],a[2],1);
            if (!(p[2]>2 && p[2]<34)) continue;
            const float u=(p[0]/p[2]-1.5f)*.25f,v=(p[1]/p[2]-1.5f)*.25f;
            if (!(u>=0 && v>=0 && u<w-1 && v<h-1)) continue;
            const int x=int(u),y=int(v),i=y*w+x;
            bool visible=true;
            V target{};
            for (int j:{i,i+1,i+w,i+w+1}) {
                const auto& cell=grid[j];
                if (cell.kind==SurfaceVertex::Traffic || cell.kind==SurfaceVertex::Sky ||
                    !(std::abs(cell.camera_z-p[2])<.09f+.015f*p[2])) {
                    visible=false;
                    break;
                }
                const auto b=cell.bgr;
                const float wx=(j-i)%w ? u-x : 1-(u-x);
                const float wy=j-i>=w ? v-y : 1-(v-y);
                target+=V(b[2],b[1],b[0])*(wx*wy);
            }
            const V change=target-sample.raw;
            if (!visible || change.dot(change)>3*32*32 || excluded(a)) continue;
            float depth_error=-1;
            if (!raw_z.empty()) {
                const int col=int(p[0]/(4*p[2])),row=int(p[1]/(4*p[2]));
                const float hit=raw_z(row,col);
                if (hit>0 && std::isfinite(hit)) {
                    const float error=std::abs(hit-p[2]);
                    // Disagreement beyond this band is an occlusion or
                    // a different surface, not a valid paired observation.
                    if (error>.15f+.025f*p[2]) continue;
                    if (!sample.anchored) {
                        depth_error=std::min(1.f,error/(.09f+.015f*p[2]));
                        ++stats.depth_pairs;
                    }
                }
            }
            for (int k=0;k<3;++k) {
                stats.before+=std::abs(sample.base[k]-target[k])/3.;
                stats.after+=std::abs(sample.prediction[k]-target[k])/3.;
            }
            learn(sample,target,gradient,depth_error);
            ++stats.pairs;
        }
        pending_.clear();
        if (stats.pairs<16 || stats.depth_pairs<4)
            depth_trained_=std::max(0,depth_trained_-1);
        if (stats.pairs<16) return;
        auto update=[](auto& a,const auto& g,float step) {
            for (int i=0;i<a.rows*a.cols;++i)
                a.val[i]=std::clamp(.999f*a.val[i]+step*g.val[i],-1.5f,1.5f);
        };
        update(weights_.last,gradient.last,.24f/stats.pairs);
        update(weights_.first,gradient.first,.06f/stats.pairs);
        if (stats.depth_pairs>=4) {
            update(weights_.uncertainty,gradient.uncertainty,.20f/stats.depth_pairs);
            depth_trained_=std::min(depth_trained_+1,8);
        }
        trained_=std::min(trained_+1,12);
    }

    void adapt(Splat& p,const DecoderBatch::Row& row,size_t index,bool anchored=false) {
        if (anchored) {
            // The base decoder can move a non-road sample. Keep the surface
            // builder's position when its cell has a matching direct return.
            p.x=row[2]; p.y=row[3]; p.z=row[4];
            ++stats.anchors;
        }
        if (row[8]*35<2 || !row[10]) return;
        const V raw=V(row.data()+24)*255.f,base(p.r,p.g,p.b);
        const V residual=(raw-base)*(1.f/16);
        Feature x;
        for (int k=0;k<3;++k) {
            x[k]=std::clamp(residual[k],-1.f,1.f);
            x[4+k]=raw[k]/127.5f-1;
        }
        x[3]=row[8]; x[7]=row[15]; x[8]=row[11]; x[9]=row[14];
        x[10]=std::min(1.f,row[16]); x[11]=1;
        if (trained_) {
            const auto hidden=encode(x);
            const auto y=weights_.last*hidden;
            if (!anchored && depth_trained_) {
                const float uncertainty=weights_.uncertainty.dot(hidden);
                const float strength=std::clamp((uncertainty-.20f)*2.f,0.f,1.f)*
                                     (float(depth_trained_)/8.f);
                // Tighten high-uncertainty footprints without displacing
                // geometry or expanding across nearby depth boundaries.
                if (strength>0) {
                    p.radius*=1-.10f*strength;
                    p.opacity=cv::saturate_cast<uchar>(p.opacity*(1-.14f*strength));
                    ++stats.tightened;
                }
            }
            const float ramp=trained_*(1.f/12);
            const float gain=(row[12]>.5f?.5f:1.f)*ramp;
            uchar* channels[]={&p.r,&p.g,&p.b};
            for (int k=0;k<3;++k)
                *channels[k]=cv::saturate_cast<uchar>(base[k]+gain*std::clamp(12*y[k],-9.f,9.f));
            // Attenuate only the uncertain part of the original opacity.
            p.opacity=cv::saturate_cast<uchar>(p.opacity*(1-gain*.12f*
                    std::clamp(y[3]-.5f,0.f,1.f)));
            ++stats.adapted;
        }
        if (index%12==0 && pending_.size()<capacity)
            pending_.push_back({V(p.x,p.y,p.z),raw,base,V(p.r,p.g,p.b),x,anchored});
    }
};
} // namespace lidar_core::nodes::view
