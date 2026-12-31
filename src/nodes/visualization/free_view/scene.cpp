#include "scene.h"
#include "native_scene.h"
#include "3rd_party/log_mgr/log_mgr.h"
#include "composite.h"
#include "raster.h"
#include <algorithm>
#include <future>
#include <fstream>
#include <filesystem>
#include <opencv2/imgcodecs.hpp>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace lidar_core::nodes::view {
NeuralStats blendNeuralLayer(const cv::Mat& rgba,const cv::Mat& z,const cv::Mat1f& tracks,
                             cv::Mat& image,cv::Mat1f& depth) {
    if (image.type()!=CV_8UC3 || image.size()!=depth.size() ||
        (!tracks.empty() && tracks.size()!=image.size()) || rgba.size()!=image.size() || rgba.type()!=CV_8UC4 ||
        z.size()!=image.size() || z.type()!=CV_16UC1)
        throw std::runtime_error("invalid neural layer");
    // Blend only low spatial frequencies where depth agrees. This retains
    // fine camera detail while damping exposure changes between views.
    cv::Mat low;
    cv::GaussianBlur(image,low,{7,7},1.6);
    NeuralStats stats;
    for (int y=0;y<image.rows;++y) for (int x=0;x<image.cols;++x) {
        const auto p=rgba.at<cv::Vec4b>(y,x);
        const float d=z.at<uint16_t>(y,x)*.001f;
        auto& old=depth(y,x);
        if (p[3]<=205 || d<1.f || d>45.f ||
            (!tracks.empty() && tracks(y,x)<1.e20f)) continue;
        const float confidence=std::min(1.f,(p[3]-205)/45.f);
        auto& bgr=image.at<cv::Vec3b>(y,x);
        if (old>0 && old<1.e20f) {
            const float agree=1.f-std::abs(old-d)/(.20f+.045f*d);
            if (agree<=0) continue;
            const auto base=low.at<cv::Vec3b>(y,x);
            for (int c=0;c<3;++c) {
                const int delta=std::clamp(p[c]-base[c],-40,40);
                bgr[c]=cv::saturate_cast<uchar>(bgr[c]+.4f*confidence*agree*delta);
            }
            ++stats.stabilized;
        } else {
            const float w=.66f*confidence;
            for (int c=0;c<3;++c) bgr[c]=cv::saturate_cast<uchar>(bgr[c]+w*(p[c]-bgr[c]));
            if (w>.5f) old=d;
            ++stats.filled;
        }
    }
    return stats;
}

namespace {

// Correct parallax on the distant road using the local ground plane. The sky
// uses rotation only. Neither contributes finite depth to the overlay buffer.
void distantBackground(const MeshView& m,const CameraSurfaces& s,const core::TemporalOccupancyPacket& pose,
                       const cv::Mat1b& residual,cv::Mat& img) {
    if (s.sky.empty() || s.sky.size()!=s.pixels.size()) return;
    const cv::Vec3f right(m.axes),up(m.axes+3),forward(m.axes+6);
    const float height=std::max(1.f,m.eye[2]-float(pose.ego_z)-s.plane[2]);
    std::vector<cv::Vec3f> offsets;
    for (const auto& camera:s.sky) offsets.push_back(cv::Vec3f(m.eye)-camera.eye);
    cv::parallel_for_(cv::Range(0,m.height),[&](const cv::Range& rows) {
        for (int y=rows.start;y<rows.end;++y) {
            const auto base=forward+up*((.5f*m.height-y-.5f)/m.focal);
            // FreeView cameras are level in roll. Restrict projection to the distant
            // horizon and sky so the recorded car and near ground cannot leak in.
            if (base[2]<-.16f) continue;
            const float inverse=std::clamp(-base[2]/height,0.f,1.f/24);
            for (int x=0;x<m.width;++x) {
                const int t=residual(y,x);
                if (t<4) continue;
                const auto ray=base+right*((x+.5f-.5f*m.width)/m.focal);
                float best=0;
                cv::Vec3b bg(0,0,0);
                for (size_t k=0;k<s.sky.size();++k) {
                    const auto p=s.sky[k].rays*(ray+offsets[k]*inverse);
                    if (!(p[2]>best)) continue;
                    const float u=p[0]/p[2],v=p[1]/p[2];
                    const auto& source=s.pixels[k];
                    if (!(u>=0 && v>=0 && u<source.cols && v<source.rows)) continue;
                    bg=source(int(v),int(u));
                    best=p[2];
                }
                auto& out=img.at<cv::Vec3b>(y,x);
                for (int c=0;c<3;++c)
                    out[c]=cv::saturate_cast<uchar>(out[c]+(t*bg[c]+127)/255);
            }
        }
    });
}

// Fixed-view offline comparison. Never feed a learned pixel into the map or planning.
void neuralLayer(const Camera& camera,const MeshView& m,uint64_t id,uint64_t stamp,
                 cv::Mat& image,cv::Mat1f& depth,const cv::Mat1f& tracks) {
    namespace fs=std::filesystem;
    const auto name=std::to_string(id);
    const nlohmann::json lens={{"width",m.width},{"height",m.height},{"focal",m.focal},
        {"eye",m.eye},{"axes",m.axes},{"timestamp_ns",stamp},{"frame",id}};
    if (!camera.camera_dump.empty()) {
        std::ofstream out(fs::path(camera.camera_dump)/(name+".json"));
        if (!(out<<lens<<std::endl)) throw std::runtime_error("camera dump failed");
    }
    if (camera.neural_layers.empty()) return;
    const fs::path dir(camera.neural_layers);
    std::ifstream file(dir/(name+".json"));
    if (nlohmann::json::parse(file)!=lens) throw std::runtime_error("neural camera mismatch");
    auto rgba=cv::imread((dir/(name+".png")).string(),cv::IMREAD_UNCHANGED);
    auto z=cv::imread((dir/(name+".tiff")).string(),cv::IMREAD_UNCHANGED);
    const auto stats=blendNeuralLayer(rgba,z,tracks,image,depth);
    LOG_INFO_FMT("[NeuralLayer] frame={} filled={} stabilized={}",id,stats.filled,stats.stabilized);
}

void rasterCpu(const std::vector<Projected>& pts, cv::Mat& img, cv::Mat1f& z) {
    if (z.empty()) z=cv::Mat1f(img.size(),1.e30f);
    auto* depth=z.ptr<float>();
    std::vector<cv::Vec4f> sum(img.total(), cv::Vec4f::all(0));
    for (bool blend : {false,true}) {
        for (const auto& p:pts) {
            for (int y=p.y0; y<=p.y1; ++y) {
                const float dy=y-p.v;
                for (int x=p.x0; x<=p.x1; ++x) {
                    const int k=y*img.cols+x;
                    const float dx=x-p.u, d=gaussianDistance(p,dx,dy);
                    if (d>p.cutoff) continue;
                    if (!blend) depth[k]=std::min(depth[k],p.depth);
                    else if (p.depth<=depth[k]+p.tolerance) {
                        const float a=p.opacity*std::exp(-.5f*d);
                        sum[k]+=cv::Vec4f(a*p.b,a*p.g,a*p.r,a);
                    }
                }
            }
        }
    }
    auto* pixels=img.ptr<cv::Vec3b>();
    for (size_t i=0; i<sum.size(); ++i) {
        const auto& s=sum[i];
        if (s[3]>0) for (int j=0; j<3; ++j)
            pixels[i][j]=cv::saturate_cast<unsigned char>(s[j]/s[3]);
    }
}

template<class Grid, class Color>
Points extractSurface(const Grid& s,float resolution,Color color) {
    Points points;
    if (s.width<=0 || s.height<=0 || s.depth<=0 || !(resolution>0) ||
        s.classes.size()/s.width/s.height!=size_t(s.depth) ||
        s.classes.size()!=size_t(s.width)*s.height*s.depth) return points;
    for (int x=0;x<s.width;++x) for (int y=0;y<s.height;++y) for (int z=0;z<s.depth;++z) {
        const size_t i=(size_t(x)*s.height+y)*s.depth+z;
        const auto cls=s.classes[i];
        if (!cls) continue;
        if (x>0 && y>0 && z>0 && x+1<s.width && y+1<s.height && z+1<s.depth &&
            s.classes[i-size_t(s.height)*s.depth] && s.classes[i+size_t(s.height)*s.depth] &&
            s.classes[i-s.depth] && s.classes[i+s.depth] &&
            s.classes[i-1] && s.classes[i+1]) continue;
        const auto bgr=color(i,cls);
        points.push_back({s.origin_x+(x+.5f)*resolution,s.origin_y+(y+.5f)*resolution,
                           s.origin_z+(z+.5f)*resolution,.43f*resolution,bgr[2],bgr[1],bgr[0]});
    }
    return points;
}

} // namespace

std::shared_ptr<const Points> surfacePoints(const core::TemporalOccupancySnapshot& s) {
    const auto& palette=temporalMapSemanticColors();
    const bool colored=s.hasColor();
    return std::make_shared<Points>(extractSurface(s,s.resolution,[&](size_t i,uint8_t cls) {
        if (!colored) return palette[cls<palette.size()?cls:0];
        return s.color_valid[i] ? cv::Vec3b(s.rgb[3*i+2],s.rgb[3*i+1],s.rgb[3*i])
                                : cv::Vec3b(50,44,44);
    }));
}

// Only reliable, shared 3D samples constrain relative exposure. A small
// diagonal prior anchors the mean gain and handles disconnected lenses.
std::array<float,6> nativeExposure(const CameraSurfaces& s) {
    std::array<float,6> gains{1,1,1,1,1,1};
    const int n=int(s.sky.size());
    if (!n || n>6 || s.grids.size()!=s.sky.size() || s.width<2 || s.height<2) return gains;
    for (const auto& grid:s.grids) if (grid.size()!=size_t(s.width)*s.height) return gains;
    auto luma=[](const SurfaceVertex& v) {
        if (v.kind==SurfaceVertex::Sky || v.kind==SurfaceVertex::Traffic ||
            v.kind==SurfaceVertex::Discontinuity || !(v.camera_z>2 && v.camera_z<35)) return 0.f;
        return .114f*v.bgr[0]+.587f*v.bgr[1]+.299f*v.bgr[2];
    };
    cv::Matx<float,6,6> a=cv::Matx<float,6,6>::eye()*2.f;
    cv::Vec<float,6> b=cv::Vec<float,6>::all(0);
    std::vector<float> ratios;
    for (int i=0;i<n;++i) for (int j=i+1;j<n;++j) {
        ratios.clear();
        const auto& cam=s.sky[j];
        for (int y=3;y<s.height;y+=7) for (int x=3;x<s.width;x+=7) {
            const auto& v=s.grids[i][y*s.width+x];
            const float l=luma(v);
            if (!(l>24 && l<226)) continue;
            const auto p=cam.rays*(v.world-cam.eye);
            if (!(p[2]>2)) continue;
            const float u=p[0]/(4*p[2]),h=p[1]/(4*p[2]);
            if (!(u>=0 && h>=0 && u<s.width && h<s.height)) continue;
            const auto& other=s.grids[j][int(h)*s.width+int(u)];
            const float r=luma(other);
            if (r>24 && r<226 && std::abs(p[2]-other.camera_z)<.08f+.025f*p[2])
                ratios.push_back(std::log(r/l));
        }
        if (ratios.size()<8) continue;
        auto mid=ratios.begin()+ratios.size()/2;
        std::nth_element(ratios.begin(),mid,ratios.end());
        const float weight=std::min(8.f,float(ratios.size())/8);
        const float delta=std::clamp(*mid,-.22f,.22f)*weight;
        a(i,i)+=weight; a(j,j)+=weight; a(i,j)-=weight; a(j,i)-=weight;
        b[i]+=delta; b[j]-=delta;
    }
    const auto x=a.solve(b,cv::DECOMP_CHOLESKY);
    for (int i=0;i<n;++i) gains[i]=std::exp(std::clamp(x(i),-.12f,.12f));
    return gains;
}

Points occupancySurface(const core::OccupancyPacket& grid) {
    if (!grid.gridValid() || grid.classes.size()!=grid.cellCount())
        throw std::invalid_argument("invalid semantic occupancy geometry");
    // Use muted base colors so the existing planning and tracking overlays stay legible.
    return extractSurface(grid,grid.voxel_size,[&](size_t i,uint8_t cls) {
        if (cls==9 || cls==10) return cv::Vec3b(74,91,48);
        if (cls==11 || cls==12 || cls==17) return cv::Vec3b(89,75,63);
        const float shade=.55f+.45f*float(i%grid.depth)/grid.depth;
        return cv::Vec3b(64,75,225)*shade;
    });
}

cv::Mat Scene::render(const Camera& camera, bool gpu, TemporalResolve* history) const {
    if (history && (reset_map || !surfaces || pose.frame_id<history->id || pose.frame_id-history->id>1 ||
                    int(pose.pose_source)!=history->source)) *history={};
    if (history && camera.vehicle) {
        history->wheels.update(pose.ego_x,pose.ego_y,pose.ego_yaw);
        if (!camera.taa) { history->source=int(pose.pose_source); history->id=pose.frame_id; }
    }
    auto view = camera.world(pose);
    if (camera.virtual_view && perception) {
        cv::Mat img(view.height,view.width,CV_8UC3,cv::Scalar(37,28,22));
        cv::Mat1f depth=virtualGround(*perception,meshView(view),img);
        composite(view,pose,nullptr,camera.ego_vehicle,{},img,depth,perception.get(),camera.virtual_layers,
                  {},navigation.get(),simulation_time,nullptr,camera.vehicle.get(),{},&view,false,false,nullptr);
        paintLegend(*perception,camera.virtual_layers,img);
        return img;
    }
    if (points) {
        view.width*=camera.supersample;
        view.height*=camera.supersample;
        const auto output=view;
        if (camera.environment_height && surfaces && !surfaces->grids.empty()) {
            view.width=cvRound(double(view.width)*camera.environment_height/view.height);
            view.height=camera.environment_height;
        }
        cv::Mat img(view.height,view.width,CV_8UC3);
        cv::Mat1f depth,tracks;
        cv::Mat1b from_map;
        if (surfaces || camera.ego_vehicle || camera.native_scene) depth.create(img.size());
        auto mesh=meshView(view);
        const bool textured=surfaces && !surfaces->grids.empty();
        const bool resident=gpu && textured && history && surfaces->version>=58 && surfaces->reality;
        const bool direct=camera.native_scene && camera.background!=Camera::Background::Online;
        if (camera.native_scene && (!gpu || (!direct && !resident)))
            throw std::runtime_error("Native scene requires CUDA and a resident renderer for the online backdrop");
        std::future<VehicleLayer> body;
        if ((resident || (camera.gaussian_refine && surfaces && history)) && camera.ego_vehicle && camera.vehicle) {
            const float height=simulation_time<0 ? -surfaces->plane[2] : 1.84f;
            if (camera.ego_lighting && !history->vehicle) history->vehicle=makeVehicleDevice();
            body=std::async(std::launch::async,[&,height,motion=history->wheels] {
                return prepareVehicle(output,pose,height,*camera.vehicle,motion,surfaces->ego_light,
                                      camera.ego_lighting ? surfaces.get() : nullptr,history->vehicle.get());
            });
        }
        if (!direct && gpu && (!points->empty() || textured)) {
            RasterTimings stats;
            TextureInput texture{};
            std::vector<const void*> grids;
            std::vector<const unsigned char*> pixels;
            if (textured) {
                static_assert(sizeof(GridVertex)==sizeof(SurfaceVertex) &&
                              offsetof(SurfaceVertex,bgr)==offsetof(GridVertex,b));
                std::copy_n(surfaces->road_to_world.val,9,mesh.road);
                for (const auto& grid:surfaces->grids) {
                    if (grid.size()!=size_t(surfaces->width)*surfaces->height)
                        throw std::runtime_error("Invalid camera surface dimensions");
                    grids.push_back(grid.data());
                }
                const auto& road=surfaces->road;
                texture={grids.data(),int(grids.size()),surfaces->width,surfaces->height,
                         road.data,road.cols,road.rows,surfaces->reality};
                for (const auto& mat:surfaces->pixels) {
                    if (mat.cols!=4*surfaces->width || mat.rows!=4*surfaces->height || !mat.isContinuous())
                        throw std::runtime_error("Invalid texture dimensions");
                    pixels.push_back(mat.data);
                }
                if (pixels.size()==grids.size()) texture.pixels=pixels.data();
                if (!resident) from_map.create(img.size());
                texture.tiled=surfaces->tiled;
                if (surfaces->version>=35) texture.timings=&stats;
            }
            if (resident) {
                DisplayBatch batch{};
                batch.points=points->data(); batch.count=points->size();
                batch.live=texture; batch.camera=mesh;
                batch.frame=pose.frame_id; batch.pose_source=int(pose.pose_source);
                batch.id=upload_id;
                batch.temporal=camera.taa;
                batch.sample_us=std::chrono::duration_cast<std::chrono::microseconds>(
                    sample_time.time_since_epoch()).count();
                tracks=renderResident(view,*surfaces,batch,img,depth,*history);
            } else if (!rasterCuda(points->data(),points->size(),mesh,textured?&texture:nullptr,
                            upload_id,img.data,depth.ptr<float>(),from_map.data))
                throw std::runtime_error("CUDA rasterization failed, try view3d_device=cpu");
            if (texture.timings)
                LOG_INFO_FMT("[RenderCost] frame={} tiled={} overflow={} gaussian_ms={:.3f} texture_ms={:.3f} download_ms={:.3f}",
                             pose.frame_id,stats.tiled,stats.overflow_tiles,stats.gaussian_ms,
                             stats.texture_ms,stats.download_ms);
        } else if (!direct) {
            img.setTo(cv::Scalar(16,12,12));
            if (!depth.empty()) depth.setTo(1.e30f);
            std::vector<Projected> pts;
            pts.reserve(points->size()/2);
            Projected footprint;
            for (const auto& p:*points)
                if (projectSplat(p,mesh,textured,footprint)) pts.push_back(footprint);
            if (!pts.empty()) rasterCpu(pts,img,depth);
        }
        if (camera.native_scene) {
            const auto begin=std::chrono::steady_clock::now();
            cv::Mat1b residual;
            if (camera.background==Camera::Background::Distant && surfaces)
                residual.create(img.size());
            NativeRefinement refinement;
            if (camera.gaussian_refine) {
                refinement.live=actors.get();
                if(camera.incremental) {
                    if(!measured) throw std::runtime_error("Missing paired rolling geometry");
                    refinement.measured=measured.get();
                }
                refinement.motion_ns=motion_ns;
                refinement.quality=camera.gaussian_quality;
                refinement.temporal=camera.taa;
                refinement.reset=reset_map;
                refinement.pose_source=int(pose.pose_source);
                if (camera.follow && camera.orbit_clearance>0) {
                    // Leave room for the entire ego vehicle as the user zooms or pans.
                    const float ego_depth=mesh.axes[6]*(pose.ego_x-mesh.eye[0])+
                        mesh.axes[7]*(pose.ego_y-mesh.eye[1])+mesh.axes[8]*(pose.ego_z-mesh.eye[2]);
                    refinement.static_clearance=std::clamp(ego_depth-3.5f,0.f,camera.orbit_clearance);
                }
                if (refinement.quality>=74 && surfaces && !surfaces->sky.empty()) {
                    static_assert(sizeof(GridVertex)==sizeof(SurfaceVertex) &&
                                  offsetof(GridVertex,pad)==offsetof(SurfaceVertex,kind) &&
                                  SurfaceVertex::Ground==1 && SurfaceVertex::Discontinuity==3 &&
                                  SurfaceVertex::Structure==7 && SurfaceVertex::Traffic==8 && SurfaceVertex::Sky==9);
                    const auto& s=*surfaces;
                    if (s.sky.size()>6 || s.sky.size()!=s.grids.size() || s.pixels.size()!=s.sky.size())
                        throw std::runtime_error("Incomplete native camera batch");
                    refinement.upload_id=upload_id;
                    refinement.ground_height=std::max(1.f,mesh.eye[2]-float(pose.ego_z)-s.plane[2]);
                    refinement.grid_width=s.width;
                    refinement.grid_height=s.height;
                    const bool estimate=refinement.quality>=76 && !camera.native_scene->hasTimedExposure();
                    const auto gains=estimate ? nativeExposure(s) : std::array<float,6>{};
                    for (size_t k=0;k<s.sky.size();++k) {
                        if (!s.pixels[k].isContinuous() || s.pixels[k].cols!=4*s.width ||
                            s.pixels[k].rows!=4*s.height || s.grids[k].size()!=size_t(s.width)*s.height)
                            throw std::runtime_error("Invalid native RGB-D camera");
                        auto& c=refinement.views[refinement.cameras++];
                        std::copy_n(s.sky[k].rays.val,9,c.rays);
                        std::copy_n(s.sky[k].eye.val,3,c.eye);
                        c.bgr=s.pixels[k].data;
                        c.grid=reinterpret_cast<const GridVertex*>(s.grids[k].data());
                        if (estimate) c.gain=gains[k];
                    }
                    if (refinement.quality>=76) residual.release();
                }
                if (surfaces && !surfaces->road.empty() && surfaces->road.isContinuous()) {
                    auto local=surfaces->road_to_world.get_minor<3,3>(0,0);
                    for (int i=0;i<3;++i) local(i,2)-=mesh.eye[i];
                    cv::Matx33f inverse;
                    if (cv::invert(cv::Matx33f(mesh.axes)*local,inverse)) {
                        std::copy_n(inverse.val,9,refinement.inverse);
                        refinement.road=surfaces->road.data;
                        refinement.width=surfaces->road.cols;
                        refinement.height=surfaces->road.rows;
                    }
                }
            }
            camera.native_scene->render(mesh,pose.frame_id,pose.timestamp_ns,img.data,
                                        depth.ptr<float>(),!direct,residual.data,
                                        camera.gaussian_refine ? &refinement : nullptr);
            if (!residual.empty()) distantBackground(mesh,*surfaces,pose,residual,img);
            const auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin);
            LOG_INFO_FMT("[NativeScene] frame={} render_ms={:.3f}",pose.frame_id,ms.count());
        }
        if (!camera.camera_dump.empty() || !camera.neural_layers.empty()) {
            if (!resident && !direct) throw std::runtime_error("neural replay requires resident CUDA rendering");
            neuralLayer(camera,mesh,pose.frame_id,pose.timestamp_ns,img,depth,tracks);
        }
        const auto layer=body.valid() ? body.get() : VehicleLayer{};
        if (surfaces || camera.ego_vehicle || perception || navigation)
            composite(view,pose,surfaces.get(),camera.ego_vehicle,from_map,img,depth,
                      perception.get(),camera.layers,texture_tiles,navigation.get(),simulation_time,
                      camera.taa ? history : nullptr,camera.vehicle.get(),
                      history ? history->wheels : VehicleMotion{}, &output, gpu,resident || direct,
                      layer.z.empty() ? nullptr : &layer);
        else cv::putText(img,"Gaussian frame "+std::to_string(pose.frame_id),{8,18},
                    cv::FONT_HERSHEY_SIMPLEX,.5,{230,230,235},1,cv::LINE_AA);
        if (camera.supersample>1)
            cv::resize(img,img,{camera.lens.width,camera.lens.height},0,0,cv::INTER_AREA);
        if (perception) paintLegend(*perception,camera.layers,img);
        if (camera.show_inset && !inset.empty()) inset.copyTo(img(cv::Rect(14,img.rows-inset.rows-26,inset.cols,inset.rows)));
        return img;
    }
    // The camera has already been transformed into the world frame.
    core::TemporalOccupancyPacket origin;
    origin.frame_id = pose.frame_id;
    return renderTemporalMap3D(*pose.snapshot, origin, view);
}
} // namespace lidar_core::nodes::view
