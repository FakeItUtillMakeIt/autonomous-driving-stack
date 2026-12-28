#pragma once
#include "camera_surface.h"
#include "gaussian_packet.h"
#include <algorithm>
#include <deque>
#include "scene_decoder.h"
#include "online_radiance.h"
#include "persistent_scene.h"
#include <array>

namespace lidar_core::nodes::view {

// A degree-one real spherical harmonic is a linear function of the
// unit viewing direction. Absorb basis constants into the coefficients.
struct DirectionalFit {
    cv::Vec3f mean{}, direction{};
    cv::Matx33f cross=cv::Matx33f::zeros();
    float spread=0;
    int count=0;

    void observe(cv::Vec3f ray,cv::Vec3b bgr) {
        cv::Vec3f rgb(bgr[2],bgr[1],bgr[0]);
        const auto dc=rgb-mean, dr=ray-direction;
        if (count && dc.dot(dc)>3*45*45) return;
        ++count;
        mean+=dc*(1.f/count);
        direction+=dr*(1.f/count);
        // Online centred cross-covariance for a regularized gradient step.
        spread+=dr.dot(ray-direction);
        for (int c=0;c<3;++c)
            for (int j=0;j<3;++j) cross(c,j)+=dc[c]*(ray[j]-direction[j]);
    }

    void finish(Splat& point) const {
        point.r=cv::saturate_cast<uchar>(mean[0]);
        point.g=cv::saturate_cast<uchar>(mean[1]);
        point.b=cv::saturate_cast<uchar>(mean[2]);
        point.dense_support=uchar(count);
        if (count<3 || spread<.002f) return;
        for (int j=0;j<3;++j) {
            point.mean_direction[j]=cv::saturate_cast<signed char>(127*direction[j]);
            for (int c=0;c<3;++c)
                point.sh[3*c+j]=cv::saturate_cast<signed char>(cross(c,j)/(spread+.08f));
        }
    }
};

// This transient layer never enters measured tiles, occupancy or planning.
class DenseSplats {
    struct Sample { float z; cv::Vec3b bgr; };
    struct Camera {
        cv::Matx34f projection;
        cv::Vec3f eye;
        std::vector<Sample> samples;
    };
    using Frame=std::vector<Camera>;
    std::deque<Frame> history_;
    std::vector<OnlineRadiance> adaptation_;
    uint64_t timestamp_=0;
    int width_=0,height_=0;
    uint64_t last_=0;
    core::PoseSource source_{};
    cv::Vec3f centre_{};

    static cv::Vec3f unit(cv::Vec3f p) {
        return p*(1.f/std::sqrt(std::max(1.e-12f,p.dot(p))));
    }

    void addHistory(size_t k,cv::Vec3f world,DirectionalFit& fit) const {
        for (const auto& frame : history_) {
            const auto& cam=frame[k];
            const auto uv=cam.projection*cv::Vec4f(world[0],world[1],world[2],1);
            if (!(uv[2]>1)) continue;
            float x=(uv[0]/uv[2]+.5f)*.25f,y=(uv[1]/uv[2]+.5f)*.25f;
            if (!(x>=0 && y>=0 && x<width_ && y<height_)) continue;
            const auto& s=cam.samples[int(y)*width_+int(x)];
            if (s.z>0 && std::abs(s.z-uv[2])<.12f+.012f*uv[2])
                fit.observe(unit(cam.eye-world),s.bgr);
        }
    }

public:
    // Optional deterministic training export. An empty path never writes samples.
    using Row=std::array<float,20>;
    // 8 metadata, 12 geometric descriptors, unit normal and thickness,
    // four 12-channel observations (reference, overlapping camera, two times).
    using SceneRow=std::array<float,72>;
    bool multiview_capture=false;
    std::shared_ptr<DeviceDecoder> device;
    float decode_ms=0;
    std::shared_ptr<const SceneDecoder> decoder;
private:
    void describe(SceneRow& row,const CameraSurfaces& s,const Frame& frame,
                  const cv::Vec3f& world,int camera,int i) const {
        auto gather=[&](const Camera& cam,int k,int slot,bool past,int pixel) {
            float error=0;
            if (pixel<0) {
                const auto uv=cam.projection*cv::Vec4f(world[0],world[1],world[2],1);
                if (!(uv[2]>1.5f)) return false;
                const float x=(uv[0]/uv[2]+.5f)*.25f,y=(uv[1]/uv[2]+.5f)*.25f;
                if (!(x>=1 && y>=1 && x<width_-1 && y<height_-1)) return false;
                pixel=int(y)*width_+int(x);
                const float d=past?cam.samples[pixel].z:s.grids[k][pixel].camera_z;
                error=(d-uv[2])/(.18f+.024f*uv[2]);
                if (!(std::abs(error)<1)) return false;
            }
            auto rgb=[&](int j) {return past ? cam.samples[j].bgr:s.grids[k][j].bgr;};
            auto c=rgb(pixel);
            float* dest=row.data()+24+12*slot;
            for (int ch=0;ch<3;++ch) dest[ch]=c[2-ch]/255.f;
            int n=3;
            for (int delta:{-1,1,-width_,width_}) {
                auto other=rgb(pixel+delta);
                dest[n++]=(other[0]+2*other[1]+other[2]-c[0]-2*c[1]-c[2])/1020.f;
            }
            auto dir=unit(cam.eye-world);
            for (int j=0;j<3;++j) dest[7+j]=dir[j];
            dest[10]=error;
            dest[11]=1.f;
            return true;
        };
        gather(frame[camera],camera,0,false,i);
        for (int k=0;k<int(frame.size());++k)
            if (k!=camera && gather(frame[k],k,1,false,-1)) break;
        int slot=2;
        for (auto it=history_.rbegin();it!=history_.rend() && slot<4;++it) {
            for (int j=0;j<int(frame.size());++j) {
                int k=(j+camera)%int(frame.size());
                if (gather((*it)[k],k,slot,true,-1)) { ++slot; break; }
            }
        }
    }
public:
    std::ofstream capture;
    std::shared_ptr<const GaussianHead> network;
    size_t predicted=0;
    OnlineRadiance::Stats online;
    PersistentScene scene;
    void record(const std::string& path) {
        if (path.empty()) return;
        if (std::ifstream(path).good())
            throw std::invalid_argument("Use a new file for Gaussian training samples");
        capture.exceptions(std::ios::badbit|std::ios::failbit);
        capture.open(path,std::ios::binary);
    }
    Points build(const CameraSurfaces& surface,const std::vector<core::CameraColorObservation>& cams,
                 const std::vector<core::PointXYZI>& lidar,const core::EgoPosePacket& pose,
                 const std::vector<core::Detection>& boxes,int budget,int limit) {
        predicted=0;
        online={};
        decode_ms=0;
        const int w=surface.width,h=surface.height;
        if (!pose.valid || pose.degraded || cams.empty() || cams.size()!=surface.grids.size() ||
            w<4 || h<4 || budget<=0) {
            history_.clear();
            adaptation_.clear();
            scene={};
            return {};
        }
        const auto& t=pose.transform;
        cv::Vec3f origin(t[3],t[7],t[11]);
        if (pose.reset_map || pose.frame_id!=last_+1 || pose.source!=source_ ||
            width_!=w || height_!=h || (!history_.empty() && history_.front().size()!=cams.size()) ||
            cv::norm(origin-centre_)>5) history_.clear();
        const bool adapt=surface.version>=50 && decoder && limit;
        const bool joint=surface.version>=57 && adapt;
        if (surface.version>=50 &&
            (pose.timestamp_ns<=timestamp_ || pose.timestamp_ns-timestamp_>750000000ULL))
            history_.clear();
        if (!adapt || history_.empty() || adaptation_.size()!=cams.size()) {
            adaptation_.clear();
            if (adapt) adaptation_.resize(cams.size());
        }
        if (surface.version<54 || history_.empty()) scene={};
        timestamp_=pose.timestamp_ns;
        width_=w; height_=h; last_=pose.frame_id; source_=pose.source;
        bool save=limit && (history_.empty() || cv::norm(origin-centre_)>.45 || last_%4==0);
        cv::Matx33f inv(t[0],t[4],t[8],t[1],t[5],t[9],t[2],t[6],t[10]);
        const auto shift=-(inv*origin);
        cv::Matx44f local=cv::Matx44f::eye();
        for (int j=0;j<3;++j) {
            for (int i=0;i<3;++i) local(j,i)=inv(j,i);
            local(j,3)=shift[j];
        }
        struct Mask { float x,y,z,c,s,w,l,h; };
        std::vector<Mask> masks;
        for (const auto& b:boxes)
            masks.push_back({b.x,b.y,b.z,std::cos(b.rt),std::sin(b.rt),
                             b.w*.5f+.25f,b.l*.5f+.25f,b.h*.5f+.25f});
        auto blocked=[&](const cv::Vec3f& q) {
            for (const auto& m:masks) {
                float a=q[0]-m.x,b=q[1]-m.y;
                if (std::abs(q[2]-m.z)<m.h && std::abs(m.c*a+m.s*b)<m.w &&
                    std::abs(m.c*b-m.s*a)<m.l) return true;
            }
            return false;
        };
        Frame frame(cams.size());
        std::vector<std::vector<Row>> samples(cams.size());
        const bool exporting=capture.is_open();
        std::vector<std::vector<SceneRow>> observations(cams.size());
        for (size_t k=0;k<cams.size();++k) {
            auto& cam=frame[k];
            cam.projection=cv::Matx34f(cams[k].projection.data())*local;
            const auto& p=cam.projection;
            cam.eye=-(p.get_minor<3,3>(0,0).inv()*cv::Vec3f(p(0,3),p(1,3),p(2,3)));
        }
        std::vector<Points> parts(cams.size());
        std::vector<std::vector<unsigned char>> flags(cams.size());
        const bool batch=decoder && device;
        cameraBatch(int(cams.size()),surface.version>=21,[&](const cv::Range& range) {
            for (int k=range.start;k<range.end;++k) {
                auto& cam=frame[k];
                const auto& grid=surface.grids[k];
                if (save) {
                    cam.samples.resize(grid.size());
                    for (size_t i=0;i<grid.size();++i)
                        cam.samples[i]={grid[i].kind==SurfaceVertex::Traffic ? 0.f : grid[i].camera_z,grid[i].bgr};
                }
                // Closest observed return in each 32x32 source-pixel cell.
                const int stride=(w+7)/8;
                std::vector<float> measured(stride*((h+7)/8),INFINITY);
                cv::Mat1f raw_z;
                if (joint) raw_z=cv::Mat1f(h,w,0.f);
                for (const auto& q:lidar) {
                    float u,v,z;
                    if (core::projectLidarPoint(cams[k].projection,q.x,q.y,q.z,u,v,z) &&
                        u>=0 && v>=0 && u<4*w && v<4*h && z>1) {
                        auto& depth=measured[int(v)/32*stride+int(u)/32];
                        depth=std::min(depth,z);
                        if (joint && (std::abs(q.x)>=2.35f || std::abs(q.y)>=1.05f)) {
                            auto& cell=raw_z(int(v)/4,int(u)/4);
                            if (!cell || cell>z) cell=z;
                        }
                    }
                }
                if (adapt) adaptation_[k].observe(grid,w,h,cam.projection,[&](const cv::Vec3f& a) {
                    return blocked(inv*(a-origin));
                },raw_z);
                auto& points=parts[k];
                points.reserve(budget/cams.size());
                if (batch) {
                    observations[k].reserve(budget/cams.size());
                    flags[k].reserve(budget/cams.size());
                }
                for (int y=1;y<h-1;y+=2) for (int x=1;x<w-1;x+=2) {
                    int i=y*w+x;
                    const auto& v=grid[i];
                    float z=v.camera_z;
                    if (!(z>1.5f && z<34)) continue;
                    auto q=inv*(v.world-origin);
                    if (std::abs(q[0])<2.35f && std::abs(q[1])<1.05f) continue;
                    const float measuredZ=measured[y/8*stride+x/8];
                    const bool ground=std::abs(q[2]-surface.plane.dot(cv::Vec3f(q[0],q[1],1)))<.08f;
                    const bool supported=std::abs(z-measuredZ)<.35f+.045f*z;
                    if (!supported && (!ground || z>26 || measuredZ+.4f<z)) continue;
                    // Double the linear sampling rate in unmeasured road gaps
                    // and at colour edges, without bridging depth boundaries.
                    const auto dc=cv::Vec3f(grid[i+1].bgr)-cv::Vec3f(grid[i-1].bgr);
                    if (v.kind==SurfaceVertex::Traffic) continue;
                    const bool edge=v.kind==SurfaceVertex::Discontinuity || v.kind==SurfaceVertex::Thin ||
                        v.kind==SurfaceVertex::Foliage || v.kind==SurfaceVertex::Curb;
                    if (!edge && supported && dc.dot(dc)<900 && ((x&2) || (y&2))) continue;
                    if (blocked(q)) continue;
                    // Prefer the uniformly sampled metric road atlas at close range.
                    if (ground && !surface.road.empty() && q[0]>-8 && q[0]<14 &&
                        std::abs(q[1])<5) {
                        int u=int((q[0]+8)/.03f), v=int((q[1]+5)/.03f);
                        if (u<surface.road.cols && v<surface.road.rows && surface.road(v,u)[3]) continue;
                    }
                    auto close=[&](int j){return std::abs(grid[j].camera_z-z)<.06f*z;};
                    const bool split=!close(i-1)||!close(i+1)||!close(i-w)||!close(i+w);
                    if (split && (!edge || !supported)) continue;
                    // Only estimate a tangent from neighbours on the same side of a silhouette.
                    auto tangent=[&](int step) {
                        int l=close(i-step)?i-step:i,r=close(i+step)?i+step:i;
                        return (grid[r].world-grid[l].world)*(l==i || r==i ? 2.f : 1.f);
                    };
                    auto dx=tangent(1),dy=tangent(w);
                    auto n=unit(dx.cross(dy));
                    if (n.dot(n)<.9f) continue;
                    float radius=std::clamp(.65f*std::sqrt(std::max(dx.dot(dx),dy.dot(dy))),.035f,.19f);
                    if (edge) radius=std::min(radius,.035f+.003f*z);
                    Splat point{v.world[0],v.world[1],v.world[2],radius,0,0,0};
                    point.nx=std::lround(127*n[0]); point.ny=std::lround(127*n[1]);
                    point.nz=std::lround(127*n[2]); point.normal_scale=.18f;
                    DirectionalFit fit;
                    fit.observe(unit(cam.eye-v.world),v.bgr);
                    addHistory(k,v.world,fit);
                    point.opacity=uchar(std::min(235,(supported?155:115)+18*fit.count));
                    fit.finish(point);
                    const bool sample=exporting && (i+7*k+last_)%8<2;
                    if (network || decoder || sample) {
                        const auto ray=unit(cam.eye-v.world);
                        Row row{float(last_),float(k),point.x,point.y,point.z,
                            fit.mean[0],fit.mean[1],fit.mean[2],z/35.f,
                            std::clamp((measuredZ-z)/(.35f+.045f*z),-1.f,1.f),
                            float(supported),float(ground),float(edge),radius*5,
                            std::min(1.f,std::sqrt(dc.dot(dc))/120),
                            std::abs(n.dot(ray)),fit.count/6.f,
                            std::min(1.f,dx.dot(dx)*10),std::min(1.f,dy.dot(dy)*10),
                            (fit.mean[0]+fit.mean[1]+fit.mean[2])/765.f};
                        if (decoder || (sample && multiview_capture)) {
                            SceneRow multi{};
                            std::copy(row.begin(),row.end(),multi.begin());
                            for (int j=0;j<3;++j) multi[20+j]=n[j];
                            multi[23]=v.kind==SurfaceVertex::Foliage?.65f:v.kind==SurfaceVertex::Structure?.09f:.18f;
                            describe(multi,surface,frame,v.world,k,i);
                            const bool anchored=joint && std::abs(raw_z(y,x)-z)<.06f+.01f*z;
                            if (batch) flags[k].push_back((v.kind==SurfaceVertex::Thin) | (anchored?2:0));
                            if (batch || !decoder || exporting) observations[k].push_back(multi);
                            if (decoder && !batch) {
                                decoder->apply(point,multi.data()+8);
                                if (adapt) adaptation_[k].adapt(point,multi,points.size(),anchored);
                            }
                        } else if (sample) samples[k].push_back(row);
                        if (network) network->apply(point,row.data()+8,ray,ground);
                    }
                    if (!decoder && v.kind==SurfaceVertex::Foliage) point.normal_scale=.65f;
                    if (!batch && v.kind==SurfaceVertex::Thin) point.radius=std::min(.046f,point.radius);
                    if (!decoder && v.kind==SurfaceVertex::Structure) point.normal_scale=.09f;
                    points.push_back(point);
                }
            }
        });
        for (const auto& chunk:samples) if (!chunk.empty())
            capture.write(reinterpret_cast<const char*>(chunk.data()),chunk.size()*sizeof(Row));
        if (save) {
            centre_=origin;
            history_.push_back(std::move(frame));
            while (history_.size()>size_t(limit)) history_.pop_front();
        }
        if (batch) {
            std::vector<std::vector<DecoderBatch::Result>> logits(parts.size());
            std::vector<DecoderBatch> jobs;
            for (size_t k=0;k<parts.size();++k) {
                if (observations[k].size()!=parts[k].size()) throw std::logic_error("decoder row mismatch");
                logits[k].resize(parts[k].size());
                jobs.push_back({observations[k].data(),logits[k].data(),parts[k].size()});
            }
            decode_ms=device->infer(jobs.data(),jobs.size());
            cameraBatch(int(parts.size()),true,[&](cv::Range range) {
                for (int k=range.start;k<range.end;++k) for (size_t i=0;i<parts[k].size();++i) {
                    auto& p=parts[k][i];
                    SceneDecoder::apply(p,observations[k][i].data()+8,logits[k][i]);
                    if (adapt) adaptation_[k].adapt(p,observations[k][i],i,flags[k][i]&2);
                    if (flags[k][i]&1) p.radius=std::min(.046f,p.radius);
                }
            });
        }
        for (const auto& head:adaptation_) {
            online.pairs+=head.stats.pairs;
            online.adapted+=head.stats.adapted;
            online.depth_pairs+=head.stats.depth_pairs;
            online.tightened+=head.stats.tightened;
            online.anchors+=head.stats.anchors;
            online.before+=head.stats.before;
            online.after+=head.stats.after;
        }
        if (exporting) for (const auto& chunk:observations) if (!chunk.empty())
            capture.write(reinterpret_cast<const char*>(chunk.data()),chunk.size()*sizeof(SceneRow));
        if (network || decoder) for (const auto& part:parts) predicted+=part.size();
        // The road atlas contains only depth-checked, age-limited camera
        // observations. Seed the near-field blind spot on the fitted plane.
        if (!surface.road.empty()) {
            auto& road=parts.emplace_back();
            const auto& t=surface.road_to_world;
            cv::Vec3f n=unit(cv::Vec3f(t(0,0),t(1,0),t(2,0)).cross(
                             cv::Vec3f(t(0,1),t(1,1),t(2,1))));
            for (int y=2;y<surface.road.rows;y+=4) for (int x=2;x<surface.road.cols;x+=4) {
                const auto& c=surface.road(y,x);
                if (!c[3]) continue;
                auto p=t*cv::Vec3f(x,y,1);
                cv::Vec3f world(p[0],p[1],p[2]);
                if (blocked(inv*(world-origin))) continue;
                Splat s{p[0],p[1],p[2],.09f,c[2],c[1],c[0]};
                s.nx=std::lround(127*n[0]); s.ny=std::lround(127*n[1]);
                s.nz=std::lround(127*n[2]); s.normal_scale=.14f;
                s.dense_support=1;
                s.opacity=205;
                road.push_back(s);
            }
        }
        size_t count=0;
        for (const auto& part:parts) count+=part.size();
        Points result;
        result.reserve(std::min(count,size_t(budget)));
        const size_t capacity=surface.version>=54 && budget>=10000 ? budget-1536 : budget;
        size_t index=0;
        for (const auto& part:parts) for (const auto& point:part) {
            if (count<=capacity || index*capacity/count!=(index+1)*capacity/count)
                result.push_back(point);
            ++index;
        }
        if (surface.version>=54) {
            const auto live=result.size();
            scene.update(result,surface,cams,pose,boxes);
            if (result.size()>size_t(budget)) result.resize(budget);
            scene.restored=int(result.size()-live);
        }
        return result;
    }
};
}  // namespace lidar_core::nodes::view
