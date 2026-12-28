#pragma once
#include "camera_surface.h"
#include "texture_consensus.h"
#include <algorithm>
#include <array>
#include <cmath>

namespace lidar_core::nodes::view {

// A page of independent RGB-D patches. A one-vertex invalid gutter prevents
// interpolation between unrelated tiles in both camera mesh rasterizers.
// Only camera observations are captured. Never feed recovered colour back.
class TextureAtlas {
    using V=cv::Vec3f;
    using S=SurfaceVertex;
    using Frame=std::shared_ptr<TextureFrame>;
    static constexpr int pitch=8, side=pitch-1;
    static constexpr uint64_t life=3600000000ULL;
    struct Slot { uint64_t stamp=0; float quality=0; };
    std::vector<Slot> slots_;
    std::shared_ptr<const TextureFrame> page_;
    int width_=0,height_=0;
    std::vector<V> gain_;
    static bool usable(const S& s) {
        return s.camera_z>2 && s.camera_z<35 &&
            (s.kind==S::Ground || s.kind==S::Smooth || s.kind==S::Structure || s.kind==S::Curb);
    }

    // Estimate white balance and exposure from *the same* static points in
    // overlapping cameras, not from global averages of different scenery.
    void balance(CameraSurfaces& out,const std::vector<Frame>& views,
                 const std::vector<core::CameraColorObservation>& cams,
                 const cv::Matx33f& inverse,const V& origin) {
        const int n=int(views.size()),w=out.width,h=out.height;
        if (n<2) return;
        if (gain_.size()!=views.size()) gain_.assign(n,V::all(1));
        std::vector<cv::Matx34f> project;
        for (const auto& cam:cams) project.emplace_back(cam.projection.data());
        for (int k=0;k<n;++k) {
            std::array<std::vector<float>,3> ratios;
            for (int y=3;y<h;y+=7) for (int x=3;x<w;x+=7) {
                const S& a=views[k]->grid[y*w+x];
                if (!usable(a)) continue;
                const auto q=inverse*(a.world-origin);
                for (int l=0;l<n;++l) {
                    if (l==k) continue;
                    const auto p=project[l]*cv::Vec4f(q[0],q[1],q[2],1);
                    if (!(p[2]>2 && p[0]>=0 && p[0]<4*w*p[2] && p[1]>=0 && p[1]<4*h*p[2])) continue;
                    const int u=int(.25f*p[0]/p[2]),v=int(.25f*p[1]/p[2]);
                    if (u>=w || v>=h) continue;
                    const S& b=views[l]->grid[v*w+u];
                    if (b.kind!=a.kind || !usable(b) || std::abs(b.camera_z-p[2])>.08f+.018f*p[2]) continue;
                    for (int j=0;j<3;++j) {
                        const float c=a.bgr[j],d=b.bgr[j];
                        if (c>=25 && c<=224 && d>=25 && d<=224 && std::abs(c-d)<.4f*c)
                            ratios[j].push_back(d/c);
                    }
                }
            }
            // Link inter-camera balance to the last visible static surfaces.
            // The prior is already exposure compensated, so estimate the
            // ABSOLUTE gain for this image. Never multiply gains recursively.
            std::array<std::vector<float>,3> temporal;
            const auto* prior=out.version>=56 ? atlas::reference(out,*views[k]) : nullptr;
            if (prior) for (int y=4;y<h;y+=8) for (int x=4;x<w;x+=8) {
                const auto& cur=views[k]->grid[y*w+x];
                if (!usable(cur)) continue;
                const V q=prior->project_rays*(cur.world-prior->eye);
                if (!(q[2]>2 && q[2]<35)) continue;
                float u=q[0]/q[2],v=q[1]/q[2];
                if (!(u>=4 && v>=4 && u<4*w-4 && v<4*h-4)) continue;
                const auto& past=prior->grid[int(v/4)*w+int(u/4)];
                if (past.kind!=cur.kind || std::abs(past.camera_z-q[2])>.08f+.018f*q[2]) continue;
                const auto value=atlas::centerRgb(prior->pixels,u,v);
                const auto delta=value-V(cur.bgr);
                if (delta.dot(delta)>3*36*36) continue;
                for (int j=0;j<3;++j) if (cur.bgr[j]>=30 && cur.bgr[j]<220 &&
                        value[j]>25 && value[j]<230)
                    temporal[j].push_back(value[j]/cur.bgr[j]);
            }
            for (int j=0;j<3;++j) {
                auto& r=ratios[j];
                float target=1;
                if (r.size()>=20) {
                    auto mid=r.begin()+r.size()/2;
                    std::nth_element(r.begin(),mid,r.end());
                    target=std::clamp(std::sqrt(*mid),.91f,1.09f);
                }
                auto& history=temporal[j];
                float rate=.22f;
                if (history.size()>=32) {
                    auto mid=history.begin()+history.size()/2;
                    std::nth_element(history.begin(),mid,history.end());
                    target=.44f*target+.56f*std::clamp(*mid,.86f,1.14f);
                    rate=.50f;
                }
                gain_[k][j]+=rate*(target-gain_[k][j]);
            }
        }
        // Use fresh packed buffers to leave input views and older snapshots immutable.
        cameraBatch(n,true,[&](cv::Range range) {
            for (int k=range.start;k<range.end;++k) {
                const auto g=gain_[k];
                if (std::max({std::abs(g[0]-1),std::abs(g[1]-1),std::abs(g[2]-1)})<.005f) continue;
                cv::Mat3b lut(1,256),corrected;
                for (int i=0;i<256;++i) lut(0,i)=g*float(i);
                cv::LUT(views[k]->pixels,lut,corrected);
                out.pixels[k]=views[k]->pixels=corrected;
            }
        });
    }
public:
    int corrected=0,evicted=0;
    void update(CameraSurfaces& out,const std::vector<Frame>& views,
                const std::vector<core::CameraColorObservation>& cams,
                const cv::Matx33f& rot,const V& origin,uint64_t timestamp,uint64_t uid) {
        corrected=evicted=0;
        const int w=out.width,h=out.height;
        if (w!=width_ || h!=height_ || (!gain_.empty() && gain_.size()!=views.size())) {
            *this=TextureAtlas{};
            width_=w;
            height_=h;
        }
        if (w<pitch || h<pitch || views.empty() || views.size()!=cams.size() ||
            views.size()!=out.pixels.size()) return;
        for (const auto& p:views)
            if (p->grid.size()!=size_t(w)*h || p->pixels.size()!=cv::Size(4*w,4*h)) return;
        balance(out,views,cams,rot.t(),origin);
        // Publish the previous page only. Matching snapshots never see a
        // second copy of their own frame. Refresh at most 4 times a second.
        out.atlas=page_;
        if (page_ && timestamp-page_->timestamp<250000000ULL) return;
        auto next=std::make_shared<TextureFrame>();
        next->timestamp=timestamp;
        next->uid=uid;
        next->grid.resize(size_t(w)*h);
        next->pixels=cv::Mat3b(h*4,w*4,cv::Vec3b{});
        const int cols=w/pitch;
        slots_.resize(size_t(cols)*(h/pitch));
        struct Source {
            const TextureFrame* image=nullptr;
            int x=0,y=0;
            const TextureFrame* previous=nullptr;
        };
        std::vector<Source> best(slots_.size());
        for (size_t i=0;i<slots_.size();++i) {
            auto& slot=slots_[i];
            if (!slot.quality) continue;
            if (timestamp-slot.stamp>life) { slot={}; continue; }
            const int x=int(i%cols)*pitch,y=int(i/cols)*pitch;
            if (out.version>=44) {
                const auto& center=page_->grid[(y+side/2)*w+x+side/2];
                if (std::any_of(views.begin(),views.end(),[&](const Frame& f) {
                    return atlas::contradicted(center,*f);
                })) { ++evicted; slot={}; continue; }
            }
            best[i]={page_.get(),x,y};
        }
        for (const auto& f:views) {
            const auto& grid=f->grid;
            const auto* previous=out.version>=44 ? atlas::reference(out,*f) : nullptr;
            for (int y=0;y+side<=h;y+=pitch) for (int x=0;x+side<=w;x+=pitch) {
                const auto& mid=grid[(y+side/2)*w+x+side/2];
                if (!usable(mid)) continue;
                int detail=0;
                bool ok=true;
                for (int j=0;j<side && ok;++j) for (int i=0;i<side;++i) {
                    const auto& p=grid[(y+j)*w+x+i];
                    if (p.kind!=mid.kind || !usable(p) ||
                        std::abs(mid.camera_z-p.camera_z)>.09f+.07f*mid.camera_z) { ok=false; break; }
                    if (i) detail+=std::abs(int(p.bgr[1])-grid[(y+j)*w+x+i-1].bgr[1]);
                    if (j) detail+=std::abs(int(p.bgr[1])-grid[(y+j-1)*w+x+i].bgr[1]);
                }
                if (!ok) continue;
                const float lateral=std::abs(2*(x+side*.5f)/w-1);
                const float quality=(1-.4f*lateral)*(1+std::min(1.f,detail*.001f))/(1+.028f*mid.camera_z);
                const auto& a=mid.world;
                const unsigned hash=unsigned(cvFloor(2*a[0]))*73856093u ^
                    unsigned(cvFloor(2*a[1]))*19349663u ^ unsigned(cvFloor(2*a[2]))*83492791u;
                const size_t id=hash%slots_.size();
                auto& slot=slots_[id];
                const float retained=slot.quality*(1-.55f*float(timestamp-slot.stamp)/life);
                if (quality<=retained) continue;
                slot={timestamp,quality};
                best[id]={f.get(),x,y,previous};
            }
        }
        size_t active=0;
        for (size_t i=0;i<best.size();++i) {
            const auto& src=best[i];
            if (!src.image) continue;
            ++active;
            const int x=int(i%cols)*pitch,y=int(i/cols)*pitch;
            for (int j=0;j<side;++j)
                std::copy_n(&src.image->grid[(src.y+j)*w+src.x],side,&next->grid[(y+j)*w+x]);
            // Reused tiles are copied exactly. Never repeatedly adjust their
            // exposure or use a synthesized patch as a historical observation.
            const auto shift=src.previous ?
                atlas::correction(*src.image,*src.previous,src.x,src.y) : cv::Vec3i{};
            if (shift==cv::Vec3i{}) {
                for (int j=0;j<side*4;++j)
                    std::copy_n(&src.image->pixels(src.y*4+j,src.x*4),side*4,&next->pixels(y*4+j,x*4));
            } else {
                ++corrected;
                const auto input=src.image->pixels(cv::Rect(src.x*4,src.y*4,side*4,side*4));
                auto output=next->pixels(cv::Rect(x*4,y*4,side*4,side*4));
                cv::add(input,cv::Scalar(shift[0],shift[1],shift[2]),output);
                for (int j=0;j<side;++j) for (int dx=0;dx<side;++dx) {
                    auto& bgr=next->grid[(y+j)*w+x+dx].bgr;
                    bgr=cv::Vec3b(cv::Vec3i(bgr)+shift);
                }
            }
        }
        page_=active?next:nullptr;
    }
};
} // namespace lidar_core::nodes::view
