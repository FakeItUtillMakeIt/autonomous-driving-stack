#include "gaussian_map.h"
#include "nodes/visualization/free_view/scene.h"
#include "nodes/source/replay/decoded_images.h"
#include "nodes/source/replay/track_replay.h"
#include "camera_surface.h"
#include "observed_cuda.h"
#include "dense_splats.h"
#include "view_history.h"
#include "scan_window.h"
#include "vehicle_texture.h"
#include "nodes/visualization/depth/depth_alignment.h"
#include "nodes/visualization/depth/depth_trt.h"
#include <opencv2/imgcodecs.hpp>
#include "nodes/mapping/color/multi_camera_color_projector.h"
#include "nodes/registry/configured_node.h"
#include "3rd_party/log_mgr/log_mgr.h"
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <optional>
#include <thread>
#include <future>
#include <opencv2/core.hpp>

namespace lidar_core::nodes::view {
namespace {
struct Pending {
    std::shared_ptr<const core::OccupancyPacket> semantics;
    std::shared_ptr<core::PointCloudPacket> cloud;
    std::shared_ptr<core::EgoPosePacket> pose;
    std::shared_ptr<core::DetectionPacket> tracks;
};

// Optional offline depth supplements. Format: little-endian XYZ float32,
// then RGB and one unused byte. Raw returns take priority in shared voxels.
Points loadSupplement(const std::string& dir, uint64_t id,float radius) {
    if (dir.empty()) return {};
    const auto file=std::filesystem::path(dir)/cv::format("%06llu.bin",
        static_cast<unsigned long long>(id));
    std::ifstream in(file,std::ios::binary|std::ios::ate);
    if (!in) return {};
    const auto size=in.tellg();
    struct Sample { float xyz[3]; unsigned char rgbx[4]; };
    static_assert(sizeof(Sample)==16);
    if (size<0 || size>32000000 || size%16!=0) {
        LOG_WARN_FMT("[GaussianMap] Invalid supplement {}",file.string());
        return {};
    }
    std::vector<Sample> records(size_t(size)/16);
    in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(records.data()),size)) return {};
    Points points;
    points.reserve(records.size());
    for (const auto& s:records)
        points.push_back({s.xyz[0],s.xyz[1],s.xyz[2],radius,s.rgbx[0],s.rgbx[1],s.rgbx[2]});
    return points;
}

// Save the requested local-map snapshot in world coordinates. Use a common
// XYZRGB vertex layout, with the splat radius retained as a custom property.
bool writePly(const std::filesystem::path& path, const Points& pts) {
    std::error_code ec;
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path(),ec);
    if (ec) return false;
    std::ofstream out(path,std::ios::binary);
    if (!out) return false;
    out << "ply\nformat binary_little_endian 1.0\nelement vertex " << pts.size()
        << "\nproperty float x\nproperty float y\nproperty float z"
           "\nproperty uchar red\nproperty uchar green\nproperty uchar blue"
           "\nproperty float radius\nend_header\n";
    for (const auto& p:pts) {
        const float xyz[]={p.x,p.y,p.z};
        const unsigned char rgb[]={p.r,p.g,p.b};
        out.write(reinterpret_cast<const char*>(xyz),sizeof(xyz));
        out.write(reinterpret_cast<const char*>(rgb),sizeof(rgb));
        out.write(reinterpret_cast<const char*>(&p.radius),sizeof(p.radius));
    }
    out.close();
    return out.good();
}

class GaussianMapNode final:public core::Node {
    using Clock=std::chrono::steady_clock;
public:
    explicit GaussianMapNode(const nlohmann::json& p)
        : Node("GaussianMap"),
          options_{p.value("voxel_m",.05f),p.value("radius_m",.085f),
                   p.value("range_m",60.f),p.value("history_frames",12),
                   p.value("object_frames",3),p.value("max_points",800000),
                   p.value("refine_tracks",false)},
          map_(options_), tracked_(p.value("use_tracks",false)),
          supplement_(p.value("depth_dir","")) {
        const auto source=p.value("geometry_source","lidar");
        if (source!="occupancy" && source!="lidar")
            throw std::invalid_argument("geometry_source must be lidar or occupancy");
        from_occupancy_=source=="occupancy";
        input_paced_=p.value("input_paced",false);
        const double hz=p.value("map_hz",0.);
        if (hz!=0 && !(hz>=1 && hz<=120)) throw std::invalid_argument("invalid map_hz");
        if (hz) period_=std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(1/hz));
        surface_dir_=p.value("surface_dir","");
        engine_path_=p.value("depth_engine","");
        worker_depth_=p.value("depth_in_map_worker",false);
        if (worker_depth_ && engine_path_.empty())
            throw std::invalid_argument("depth_in_map_worker requires depth_engine");
        if (!engine_path_.empty() && (!supplement_.empty() || !surface_dir_.empty()))
            throw std::invalid_argument("depth_engine conflicts with cached depth_dir/surface_dir");
        constrain_=p.value("surface_constraints",false);
        dense_budget_=p.value("dense_splat_budget",0);
        dense_limit_=p.value("dense_keyframes",0);
        if (dense_budget_<0 || dense_budget_>200000 || (dense_budget_ && !constrain_) ||
            dense_limit_<0 || dense_limit_>10 || (dense_limit_ && !dense_budget_))
            throw std::invalid_argument("Invalid dense Gaussian budget or keyframe settings");
        vehicle_frames_=p.value("vehicle_texture_frames",0);
        if (vehicle_frames_<0 || vehicle_frames_>10 || (vehicle_frames_ && (!constrain_ || !tracked_)))
            throw std::invalid_argument("vehicle_texture_frames requires 0..10, surface_constraints and use_tracks");
        reuse_background_=p.value("reuse_background",false);
        temporal_depth_=p.value("temporal_depth",false);
        if (constrain_ && (engine_path_.empty() || from_occupancy_ || !p.value("textured_surfaces",false)))
            throw std::invalid_argument("surface_constraints requires textured LiDAR and online depth");
        road_history_=p.value("road_history_frames",options_.history);
        if (road_history_<1) throw std::invalid_argument("invalid road_history_frames");
        reality_=p.value("reality_view",false);
        covariance_=p.value("temporal_covariance",false);
        tiled_=p.value("tiled_raster",true);
        gpu_decoder_=p.value("gpu_decoder",true);
        version_=p.value("reality_version",10);
        depth_dump_=p.value("surface_dump_dir",std::string{});
        dump_stride_=p.value("surface_dump_stride",4);
        if (dump_stride_<1) throw std::invalid_argument("Invalid surface dump stride");
        early_=version_>=40 && worker_depth_ && p.value("overlap_depth",true);
        training_path_=p.value("gaussian_training_file",std::string{});
        scene_capture_=p.value("multiview_training_file",std::string{});
        if (!scene_capture_.empty() && ((version_!=25 && version_!=35) || !training_path_.empty()))
            throw std::invalid_argument("Use V2.5 or V3.5 alone for multiview export");
        if (((version_<50 || version_>60) && (version_<40 || version_>45) && (version_<30 || version_>35) && (version_<20 || version_>25) && (version_<10 || version_>15)) || (version_>10 && !reality_))
            throw std::invalid_argument("reality_version expects 10..15, 20..25, 30..35, 40..45 or 50..60 with reality_view");
        native_context_=p.value("native_context_only",false);
        if (native_context_ && (version_<58 || !constrain_ || !training_path_.empty() ||
                                !scene_capture_.empty() || !p.value("ply_path","").empty()))
            throw std::invalid_argument("native_context_only needs V5.8+ constrained surfaces without map export");
        if (version_>=20 && !native_context_) {
            const auto path=p.value("gaussian_network",std::string{});
            std::ifstream input(path);
            if (!dense_budget_ || !input)
                throw std::invalid_argument("V2 requires dense_splat_budget and gaussian_network");
            if (version_>=30) {
                if (!dense_limit_) throw std::invalid_argument("V3 needs temporal keyframes");
                auto weights=nlohmann::json::parse(input);
                if (version_>=40 && weights.value("supervision","")!="joint-image-v1")
                    throw std::invalid_argument("V4 requires the image-supervised decoder");
                decoder_=std::make_shared<SceneDecoder>(weights);
            } else network_=std::make_shared<GaussianHead>(nlohmann::json::parse(input));
        }
        textured_=p.value("textured_surfaces",false);
        sensor_height_=p.value("sensor_height_m",1.84f);
        if (!(sensor_height_>0 && sensor_height_<=10))
            throw std::invalid_argument("invalid sensor_height_m");
        ply_path_=p.value("ply_path","");
        if (!ply_path_.empty()) {
            if (!p.contains("ply_frame") || !p.at("ply_frame").is_number_unsigned())
                throw std::invalid_argument("ply_path requires non-negative ply_frame");
            ply_frame_=p.at("ply_frame").get<uint64_t>();
        }
        const auto file=p.value("tracks_file","");
        if (!file.empty()) {
            if (tracked_) throw std::invalid_argument("choose use_tracks or tracks_file");
            replay_=loadTrackFrames(file);
        }
        length_x_=!file.empty() || p.value("track_length_x",false);
        semantic_only_=p.value("semantic_only",false);
        if (semantic_only_) {
            if (!from_occupancy_ || textured_ || reality_ || !engine_path_.empty() ||
                !surface_dir_.empty() || !supplement_.empty() || temporal_depth_)
                throw std::invalid_argument("semantic_only requires untextured occupancy without depth inputs");
            return;
        }
        core::CameraProjectorConfig cfg;
        cfg.manifest_path=p.at("camera_manifest").get<std::string>();
        cfg.min_depth=p.value("camera_min_depth",.2f);
        cameras_=std::make_unique<MultiCameraColorProjector>(cfg);
    }

    ~GaussianMapNode() override { stop(); }

    bool start() override {
        if (running_) return true;
        if (cameras_ && !cameras_->loadManifest()) return false;
        if (!depth_dump_.empty()) std::filesystem::create_directories(depth_dump_);
        if (!engine_path_.empty()) {
#ifndef WITH_DEPTH_TRT
            LOG_ERROR_FMT("[DepthTRT] depth_engine requires a build with WITH_DEPTH_TRT=ON");
            return false;
#else
            if (cameras_->cameraCount()!=6) {
                LOG_ERROR_FMT("[DepthTRT] Expected a six-camera manifest");
                return false;
            }
            try {
                depth_=std::make_unique<DepthTrt>(engine_path_);
                LOG_INFO_FMT("[DepthTRT] batch=6 width={} height={} engine={}",
                             depth_->width(),depth_->height(),engine_path_);
            } catch (const std::exception& e) {
                LOG_ERROR_FMT("[DepthTRT] Startup failed: {}",e.what());
                return false;
            }
#endif
        }
        dense_.network=network_;
        dense_.decoder=decoder_;
        if (version_>=35 && gpu_decoder_ && !native_context_) dense_.device=decoder_->device();
        if (!scene_capture_.empty()) {
            dense_.multiview_capture=true;
            dense_.record(scene_capture_);
        }
        if (!training_path_.empty()) dense_.record(training_path_);
        next_={};
        running_=true;
        return true;
    }

    void stop() override {
        std::lock_guard<std::mutex> lock(mutex_);
        running_=false;
        if (mapping_.valid()) mapping_.wait();
        mapping_={};
#ifdef WITH_DEPTH_TRT
        preparation_={}; // drain work before releasing the engine
        prepared_[0].reset();
        prepared_[1].reset();
        depth_.reset();
#endif
        map_.clear();
        road_={};
        depth_history_={};
        dense_={};
        background_={};
        vehicle_textures_={};
        views_={};
        scans_={};
        pending_.clear();
        last_.reset();
    }

    bool keepOpen() const override {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!mapping_.valid()) return false;
        // Give downstream sinks another poll after the last broadcast, even
        // when they were polled before the map in Pipeline::keepOpen().
        if (mapping_.wait_for(std::chrono::seconds(0))==std::future_status::ready)
            mapping_.get();
        return true;
    }

    void pushData(std::shared_ptr<core::BasePacket> data) override {
        std::unique_lock<std::mutex> lock(mutex_);
        if (!data || !running_) return;
        const auto id=data->frame_id;
        if (last_ && id<=*last_) return;
        if (auto grid=std::dynamic_pointer_cast<core::OccupancyPacket>(data)) {
            if (version_>=24) {
                pending_[id].semantics=grid;
            } else {
                if (!from_occupancy_) throw std::invalid_argument("unexpected occupancy geometry");
                auto anchors=std::make_shared<core::PointCloudPacket>();
                anchors->frame_id=id;
                anchors->timestamp_ns=grid->timestamp_ns;
                if (semantic_only_) {
                    pending_[id].semantics=grid;
                } else {
                    anchors->points=occupancyAnchors(*grid,sensor_height_);
                    LOG_INFO_FMT("[GaussianMap] frame={} occupancy_anchors={}",id,anchors->points.size());
                }
                pending_[id].cloud=std::move(anchors);
            }
        } else if (auto cloud=std::dynamic_pointer_cast<core::PointCloudPacket>(data)) {
            if (from_occupancy_) throw std::invalid_argument("unexpected LiDAR geometry");
            pending_[id].cloud=cloud;
#ifdef WITH_DEPTH_TRT
            // Decoded RGB is published by FlashOCC. Start depth on the same
            // input while pose, fusion and instance tracks are still pending.
            // A missing pose or track can orphan an earlier preparation.
            // Drop completed work without blocking delivery of this input.
            if (version_>=58 && preparation_.valid() && prepared_id_<id &&
                preparation_.wait_for(std::chrono::seconds(0))==std::future_status::ready)
                preparation_={};
            if (early_ && cloud->replay && !preparation_.valid()) {
                const auto images=std::atomic_load(&cloud->replay->images);
                if (images && images->frame_id==id) {
                    for (auto& slot:prepared_) {
                        if (!slot) slot=std::make_shared<Prepared>();
                        if (!slot.unique()) continue;
                        prepared_id_=id;
                        preparation_=std::async(std::launch::async,[this,cloud,images,batch=slot] {
                            if (!cameras_->loadFrame(cloud->frame_id,batch->cameras,batch->rgb,images.get()))
                                throw std::runtime_error("missing camera images");
                            std::future<Points> colors;
                            if (version_>=58 && !native_context_) colors=std::async(std::launch::async,[this,cloud,batch] {
                                return colorCloud(cloud->points,batch->cameras,options_.radius);
                            });
                            batch->depth=estimate(batch->cameras,*cloud);
                            if (colors.valid()) batch->raw=colors.get();
                            return batch;
                        });
                        break;
                    }
                }
            }
#endif
        } else if (auto pose=std::dynamic_pointer_cast<core::EgoPosePacket>(data))
            pending_[id].pose=pose;
        else if (auto tracks=std::dynamic_pointer_cast<core::DetectionPacket>(data))
            pending_[id].tracks=tracks;
        else return;
        while (pending_.size()>8) {
            LOG_WARN_FMT("[GaussianMap] Missing input, dropping frame {}",pending_.begin()->first);
            pending_.erase(pending_.begin());
        }
        auto it=pending_.find(id);
        if (it==pending_.end()) return;
        auto frame=it->second;
        if (!frame.cloud || !frame.pose || (tracked_ && !frame.tracks) ||
            (version_>=24 && !frame.semantics)) return;
        pending_.erase(pending_.begin(),std::next(it));
        last_=id;
        const auto& pose=*frame.pose;
        if (pose.reset_map) {
            finishMap();
            map_.clear();
            road_={};
            depth_history_={};
        }
        if (!pose.valid || !core::isFiniteTransform(pose.transform)) return;
        // The caller is the map producer. Pace complete inputs only, never
        // the independent renderer. Re-anchor after stalls instead of bursting.
        auto sample=Clock::now();
        if (!input_paced_ && period_!=Clock::duration::zero()) {
            if (sample>=next_+period_) next_=sample;
            std::this_thread::sleep_until(next_);
            // Backdating a late input consumes the renderer's interpolation
            // buffer before the map has even started. Keep the producer clock
            // paced, but never timestamp a snapshot before its inputs arrive.
            sample=std::max(sample,next_);
            next_+=period_;
        }
        const auto started=Clock::now();
        std::vector<core::CameraColorObservation> cameras;
        const auto& slot = frame.cloud->replay;
        const auto images = slot ? std::atomic_load(&slot->images) : nullptr;
        if (cameras_ && !worker_depth_ && !cameras_->loadFrame(id,cameras,buffers_[slot_],images.get())) {
            LOG_WARN_FMT("[GaussianMap] No cameras for frame {}",id);
            return;
        }
        if (engine_path_.empty()) {
            auto out=build(frame,cameras,{},sample,started);
            lock.unlock();
            if (out) broadcast(out);
            return;
        }
#ifdef WITH_DEPTH_TRT
        // For expensive perception branches, overlap this frame's decode and
        // depth pass with the next frame's occupancy inference.
        auto result=worker_depth_ ? DepthFrame{} : estimate(cameras,*frame.cloud);
        // At most one map in flight. Two RGB buffer sets allow frame N+1 to
        // decode and infer while frame N still uses the previous images.
        finishMap();
        slot_^=1;
        std::future<std::shared_ptr<Prepared>> ready;
        if (preparation_.valid()) {
            if (prepared_id_==id) ready=std::move(preparation_);
            else if (prepared_id_<id) preparation_={};
        }
        mapping_=std::async(std::launch::async,
            [this,frame,sample,started,images,ready=std::move(ready),cameras=std::move(cameras),result=std::move(result)]() mutable {
                try {
                    // Pose and tracks are available before the neural depth
                    // result. Rebase the local LiDAR window in parallel.
                    std::future<ScanWindow::Cloud> rebased;
                    if (version_>=58 && tracked_ && textured_) {
                        rebased=std::async(std::launch::async,[this,frame] {
                            auto boxes=frame.tracks->detections;
                            if (length_x_) for (auto& b:boxes) std::swap(b.w,b.l);
                            return scans_.update(frame.cloud->points,*frame.pose,boxes,sensor_height_,version_);
                        });
                    }
                    std::shared_ptr<Prepared> batch;
                    if (ready.valid()) {
                        const auto wait_start=Clock::now();
                        batch=ready.get();
                        cameras=batch->cameras;
                        result=std::move(batch->depth);
                        LOG_INFO_FMT("[OverlapDepth] frame={} wait_ms={:.2f}",frame.cloud->frame_id,
                                     std::chrono::duration<double,std::milli>(Clock::now()-wait_start).count());
                    } else if (worker_depth_) {
                        if (!cameras_->loadFrame(frame.cloud->frame_id,cameras,buffers_[0],
                                                 images.get()))
                            throw std::runtime_error("missing camera images");
                        result=estimate(cameras,*frame.cloud);
                    }
                    auto out=build(frame,cameras,std::move(result),sample,started,std::move(rebased),
                                   batch && version_>=58 ? &batch->raw : nullptr);
                    if (out) broadcast(out);
                } catch (const std::exception& e) {
                    LOG_ERROR_FMT("[GaussianMap] Map worker failed: {}",e.what());
                }
            });
#endif
    }

private:
    void finishMap() {
        if (mapping_.valid()) mapping_.get();
    }

#ifdef WITH_DEPTH_TRT
    DepthFrame estimate(const std::vector<core::CameraColorObservation>& cameras,
                        const core::PointCloudPacket& cloud) {
        std::lock_guard<std::mutex> guard(engine_mutex_);
        if (cameras.empty()) throw std::runtime_error("empty depth batch");
        const int w=cameras.front().width,h=cameras.front().height;
        DepthTrt::Images images;
        if (cameras.size()!=images.size() || !std::all_of(cameras.begin(),cameras.end(),
            [=](const auto& c){return c.rgb && c.width==w && c.height==h;})) {
            LOG_WARN_FMT("[DepthTRT] Incomplete batch frame={}, using projected geometry",cloud.frame_id);
            return {};
        }
        for (size_t i=0;i<images.size();++i) images[i]=cameras[i].rgb;
        try {
            const auto start=Clock::now();
            auto* raw=depth_->predict(images,w,h);
            const auto predicted=Clock::now();
            const cv::Mat1f predictions(6*depth_->height(),depth_->width(),raw);
            auto result=alignDepth(cameras,cloud.points,predictions,options_.radius,sensor_height_,from_occupancy_);
            LOG_INFO_FMT("[DepthTRT] frame={} fitted={} inference_ms={:.2f} depth_ms={:.2f} scale_only={}",
                         cloud.frame_id,result.fitted,
                         std::chrono::duration<double,std::milli>(predicted-start).count(),
                         std::chrono::duration<double,std::milli>(Clock::now()-start).count(),result.scale_only);
            return result;
        } catch (const std::exception& e) {
            LOG_ERROR_FMT("[DepthTRT] Frame {} using projected geometry: {}",cloud.frame_id,e.what());
            return {};
        }
    }

#endif

    std::shared_ptr<GaussianPacket> build(const Pending& frame,
            const std::vector<core::CameraColorObservation>& cameras, DepthFrame result,
            Clock::time_point sample, Clock::time_point started,
            std::future<ScanWindow::Cloud> rebased={},Points* colors=nullptr) {
        const auto map_start=Clock::now();
        const auto id=frame.cloud->frame_id;
        const auto& pose=*frame.pose;
        Points local=!engine_path_.empty() ? std::move(result.supplement) : loadSupplement(supplement_,id,options_.radius);
        auto raw=native_context_ ? Points{} : semantic_only_ ? occupancySurface(*frame.semantics) :
                 colors ? std::move(*colors) : colorCloud(frame.cloud->points,cameras,options_.radius);
        const auto extra=local.size();
        const auto raw_count=raw.size();
        if (semantic_only_) local=std::move(raw);
        else local.insert(local.end(),raw.begin(),raw.end());
        if (textured_) {
            local.erase(std::remove_if(local.begin(),local.end(),[this](const Splat& p) {
                return isVehicleReturn(p.x,p.y,p.z,sensor_height_);
            }),local.end());
        }
        auto out=std::make_shared<GaussianPacket>();
        out->sample_time=sample;
        out->dispatch_time=frame.cloud->dispatch_time;
        out->build_start=started;
        out->reset_map=pose.reset_map || (version_>=13 && pose.degraded);
        out->frame_id=out->pose.frame_id=id;
        out->timestamp_ns=out->pose.timestamp_ns=frame.cloud->timestamp_ns;
        out->pose.ego_x=pose.transform[3];
        out->pose.ego_y=pose.transform[7];
        out->pose.ego_z=pose.transform[11];
        out->pose.ego_yaw=core::yawFromTransform(pose.transform);
        out->pose.pose_source=pose.source;
        if (!replay_.empty() && id>=replay_.size()) {
            LOG_ERROR_FMT("[GaussianMap] Missing annotation frame {}",id);
            return {};
        }
        out->world_from_lidar=pose.transform;
        auto& boxes=out->tracks;
        if (tracked_) boxes=frame.tracks->detections;
        else if (!replay_.empty()) boxes=replay_[id];
        // Map and renderer use PointPillars order (w=dx, l=dy).
        if (length_x_) for (auto& box:boxes) std::swap(box.w,box.l);
        if (temporal_depth_) {
            const size_t refined=depth_history_.refine(result.surface_cm,cameras,*frame.cloud,pose,
                                                       boxes,sensor_height_);
            LOG_INFO_FMT("[DepthHistory] frame={} refined={}",id,refined);
        }
        // Map integration and the current-frame mesh share immutable input,
        // but own disjoint state. Join before releasing the camera buffers.
        auto buildMesh=[&] {
            if (constrain_) {
                auto stats=constrainSurfaces(result.surface_cm,cameras,frame.cloud->points,boxes,sensor_height_);
                LOG_INFO_FMT("[SurfaceFit] frame={} vehicle={} wall={}",id,stats.vehicle,stats.wall);
            }
            cv::Mat depth=result.surface_cm;
            if (!surface_dir_.empty() && cameras.size()==cameras_->cameraCount()) {
                const auto file=std::filesystem::path(surface_dir_)/cv::format("%06llu.png",
                    static_cast<unsigned long long>(id));
                if (std::filesystem::exists(file)) depth=cv::imread(file.string(),cv::IMREAD_UNCHANGED);
            }
            ScanWindow::Cloud prior;
            if (version_>=22) {
                prior=rebased.valid() ? rebased.get() : scans_.update(frame.cloud->points,pose,boxes,sensor_height_,version_);
                LOG_INFO_FMT("[ScanWindow] frame={} static={}",id,prior.size());
            }
            const auto mesh_start=Clock::now();
            auto surfaces=std::make_shared<CameraSurfaces>(buildSurfaces(
                cameras,frame.cloud->points,pose.transform,depth,sensor_height_,reality_,version_,prior,boxes));
            surfaces->temporal_covariance=covariance_;
            surfaces->tiled=version_>=35 && tiled_;
            if (version_>=58) LOG_INFO_FMT("[ObservedDepth] frame={} cuda_grids={}",id,observedCudaCount());
            if (version_>=32) {
                const auto& d=surfaces->depth_stats;
                LOG_INFO_FMT("[DepthFusion] frame={} live={} temporal={} filled={} overlap={} rejected={}",
                             id,d.live,d.temporal,d.filled,d.cross_view,d.rejected);
            }
            if (frame.semantics) {
                auto n=surfaces->segment(*frame.semantics,pose.transform,cameras);
                LOG_INFO_FMT("[Layers] frame={} road={} foliage={} thin={} building={} traffic={} sky={} curb={}",
                             id,n[1],n[5],n[6],n[7],n[8],n[9],n[10]);
            }
            if (!depth_dump_.empty() && id%dump_stride_==0) {
                // Evaluation only: aligned source-camera optical Z, before any
                // display-only reprojection, in manifest order, metres.
                if (surfaces->grids.size()!=6) throw std::runtime_error("incomplete depth export");
                const auto file=std::filesystem::path(depth_dump_)/cv::format("%06llu.bin",
                        static_cast<unsigned long long>(id));
                std::ofstream output;
                output.exceptions(std::ios::failbit|std::ios::badbit);
                output.open(file,std::ios::binary);
                std::vector<float> layer;
                for (const auto& grid:surfaces->grids) {
                    layer.clear();
                    for (const auto& vertex:grid) layer.push_back(vertex.camera_z);
                    output.write(reinterpret_cast<const char*>(layer.data()),sizeof(float)*layer.size());
                }
                output.close();
            }
            road_.update(*surfaces,pose.transform,cameras,id,road_history_);
            if (native_context_) {
                // RVGS owns both static and instance geometry. Retain only the
                // calibrated road, camera rays, images and ego lighting.
                views_.update(*surfaces,pose,cameras,true);
                return surfaces;
            }
            const auto mesh_end=Clock::now();
            // Dense predictions only read grids, plane and road. Instance
            // fitting and the atlas own occluders and full-resolution pixels.
            // Join both branches before exposing the immutable snapshot.
            auto denseBranch=[&] {
                const auto begin=Clock::now();
                auto points=dense_.build(*surfaces,cameras,frame.cloud->points,pose,boxes,dense_budget_,dense_limit_);
                if (network_ || decoder_) LOG_INFO_FMT("[GaussianHead] frame={} predicted={}",id,dense_.predicted);
                if (version_>=54) {
                    const auto& cache=dense_.scene;
                    LOG_INFO_FMT("[SceneMemory] frame={} retained={} fused={} restored={}",
                                 id,cache.retained,cache.fused,cache.restored);
                }
                if (version_>=50) {
                    const auto& r=dense_.online;
                    if (version_>=57) LOG_INFO_FMT("[JointHead] frame={} depth_pairs={} tightened={} anchors={}",
                        id,r.depth_pairs,r.tightened,r.anchors);
                    LOG_INFO_FMT("[OnlineRadiance] frame={} matched={} adapted={} base_l1={:.3f} online_l1={:.3f}",
                                 id,r.pairs,r.adapted,r.before,r.after);
                }
                if (dense_.device) LOG_INFO_FMT("[DecodeGPU] frame={} kernel_ms={:.3f}",id,dense_.decode_ms);
                size_t repeated=0,directional=0;
                for (const auto& point:points) {
                    repeated+=point.dense_support>1;
                    directional+=std::any_of(std::begin(point.sh),std::end(point.sh),[](auto c){return c!=0;});
                }
                LOG_INFO_FMT("[DenseGS] frame={} points={} repeated={} directional={} ms={:.2f}",
                             id,points.size(),repeated,directional,
                             std::chrono::duration<double,std::milli>(Clock::now()-begin).count());
                out->dense=std::make_shared<Points>(std::move(points));
                return Clock::now();
            };
            auto dense_end=mesh_end;
            std::future<Clock::time_point> predictions;
            if (dense_budget_) {
                if (version_>=40) predictions=std::async(std::launch::async,denseBranch);
                else dense_end=denseBranch();
            }
            const auto instances_start=Clock::now();
            if (constrain_) surfaces->setOccluders(pose.transform,boxes);
            if (vehicle_frames_) {
                const auto reused=vehicle_textures_.update(*surfaces,pose,raw,vehicle_frames_);
                if (version_>=25) {
                    size_t total=0;
                    size_t fitted=0;
                    for (const auto& obj:surfaces->occluders) {
                        total+=obj.model.size();
                        if (version_>=43) for (const auto& p:obj.model) fitted+=p.normal_scale<.50f;
                    }
                    if (version_>=43) LOG_INFO_FMT("[VehicleFit] frame={} fitted={}",id,fitted);
                    LOG_INFO_FMT("[ObjectGS] frame={} samples={}",id,total);
                }
                LOG_INFO_FMT("[VehicleTexture] frame={} reused={}",id,reused);
            }
            if (version_>=21) {
                views_.update(*surfaces,pose,cameras);
                if (version_>=44 && pose.valid && !pose.degraded)
                    LOG_INFO_FMT("[AtlasFit] frame={} corrected={} evicted={}",id,
                                 views_.atlas().corrected,views_.atlas().evicted);
                LOG_INFO_FMT("[ViewHistory] frame={} candidates={} atlas={}",id,surfaces->candidates.size(),bool(surfaces->atlas));
            }
            if (reuse_background_) background_.update(*surfaces,pose,boxes);
            const auto instances_end=Clock::now();
            if (predictions.valid()) dense_end=predictions.get();
            if (version_>=31) {
                auto ms=[](auto d){return std::chrono::duration<double,std::milli>(d).count();};
                LOG_INFO_FMT("[SceneCosts] frame={} setup_ms={:.2f} mesh_ms={:.2f} dense_ms={:.2f} objects_history_ms={:.2f}",
                             id,ms(mesh_start-map_start),ms(mesh_end-mesh_start),ms(dense_end-mesh_end),
                             ms(instances_end-instances_start));
            }
            return surfaces;
        };
        if (native_context_) {
            out->native_context_only=true;
            out->points=std::make_shared<Points>();
            out->surfaces=buildMesh();
            LOG_INFO_FMT("[NativeContext] frame={} cameras={} build_ms={:.2f}",id,cameras.size(),
                         std::chrono::duration<double,std::milli>(Clock::now()-started).count());
            return out;
        }
        std::future<std::shared_ptr<CameraSurfaces>> mesh;
        if (textured_) {
            if (period_!=Clock::duration::zero()) mesh=std::async(std::launch::async,buildMesh);
            else out->surfaces=buildMesh();
        }
        out->points=std::make_shared<Points>(map_.update(local,pose,boxes));
        if (mesh.valid()) out->surfaces=mesh.get();
        LOG_INFO_FMT("[GaussianMap] frame={} cameras={} raw={} depth={} boxes={} points={}",
                     id,cameras.size(),raw_count,extra,boxes.size(),out->points->size());
        if (!ply_path_.empty() && id==ply_frame_ && !writePly(ply_path_,*out->points))
            LOG_ERROR_FMT("[GaussianMap] Cannot write {}",ply_path_);
        if (period_!=Clock::duration::zero())
            LOG_INFO_FMT("[GaussianMap] build_ms={:.2f} integration_ms={:.2f}",
                         std::chrono::duration<double,std::milli>(Clock::now()-started).count(),
                         std::chrono::duration<double,std::milli>(Clock::now()-map_start).count());
        return out;
    }

    bool input_paced_=false, semantic_only_=false, native_context_=false;
    Clock::duration period_{};
    Clock::time_point next_{};
    MapOptions options_;
    GaussianMap map_;
    RoadMemory road_;
    bool covariance_=false;
    bool gpu_decoder_=true,tiled_=false,early_=false;
    int version_=10;
    int road_history_;
    bool temporal_depth_, constrain_, reuse_background_, reality_=false;
    VehicleTextureMemory vehicle_textures_;
    int vehicle_frames_;
    BackgroundMemory background_;
    std::string training_path_,scene_capture_;
    std::shared_ptr<const GaussianHead> network_;
    std::shared_ptr<const SceneDecoder> decoder_;
    ViewHistory views_;
    ScanWindow scans_;
    DenseSplats dense_;
    int dense_budget_=0,dense_limit_=0;
    DepthHistory depth_history_;
    bool tracked_, textured_, length_x_, from_occupancy_, worker_depth_;
    float sensor_height_;
    std::string surface_dir_,depth_dump_;
    int dump_stride_=4;
    std::string supplement_, ply_path_;
    uint64_t ply_frame_=0;
    std::unique_ptr<MultiCameraColorProjector> cameras_;
    std::string engine_path_;
#ifdef WITH_DEPTH_TRT
    struct Prepared {
        MultiCameraColorProjector::ImageBuffers rgb;
        std::vector<core::CameraColorObservation> cameras;
        DepthFrame depth;
        Points raw;
    };
    std::shared_ptr<Prepared> prepared_[2];
    uint64_t prepared_id_=0;
    std::future<std::shared_ptr<Prepared>> preparation_;
    std::mutex engine_mutex_;
    std::unique_ptr<DepthTrt> depth_;
#endif
    MultiCameraColorProjector::ImageBuffers buffers_[2];
    unsigned slot_=0;
    mutable std::future<void> mapping_;
    mutable std::mutex mutex_;
    std::map<uint64_t,Pending> pending_;
    std::optional<uint64_t> last_;
    std::vector<std::vector<core::Detection>> replay_;
};

Register<GaussianMapNode> registration("gaussian_map");
} // namespace
} // namespace lidar_core::nodes::view
