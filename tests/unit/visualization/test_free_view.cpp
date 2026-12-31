#include <gtest/gtest.h>
#include <opencv2/imgproc.hpp>
#include <filesystem>
#include <fstream>
#include "nodes/visualization/gaussian/camera_surface.h"
#include "nodes/visualization/gaussian/anchor_surface.h"
#include "nodes/visualization/gaussian/observed_depth.h"
#include "nodes/visualization/gaussian/joint_depth.h"
#include "nodes/visualization/gaussian/dense_splats.h"
#include "nodes/visualization/gaussian/vehicle_texture.h"
#include "nodes/visualization/gaussian/view_history.h"
#include "nodes/visualization/gaussian/scan_window.h"
#include "nodes/visualization/depth/depth_alignment.h"
#include "nodes/visualization/free_view/controls.h"
#include "nodes/visualization/free_view/composite.h"
#include "nodes/visualization/free_view/disocclusion.h"
#include "nodes/visualization/free_view/scene_light.h"
#include "nodes/visualization/free_view/scene.h"
#include "nodes/visualization/free_view/native_scene.h"
#include "nodes/visualization/free_view/timeline.h"
#include "nodes/visualization/free_view/local_map.h"
#include "nodes/visualization/free_view/navigation_overlay.h"
#include "nodes/visualization/free_view/raster.h"
#include "nodes/visualization/gaussian/gaussian_map.h"
#include "lidar_core/core/node_factory.h"

namespace lidar_core::nodes::view {
namespace {



TEST(FreeView, NativeSceneRejectsConflictingInputs) {
    nlohmann::json config={{"view3d_renderer","gaussian"},{"view3d_gaussian_scene","unused"},
                           {"view3d_neural_layers","unused"}};
    EXPECT_THROW((void)Camera(config),std::invalid_argument);
    config.erase("view3d_neural_layers");
    config["view3d_gaussian_refine"]=true;
    config["view3d_gaussian_background"]="black";
    EXPECT_THROW((void)Camera(config),std::invalid_argument);
    config["view3d_gaussian_background"]="distant";
    config["view3d_device"]="cpu";
    EXPECT_THROW((void)Camera(config),std::invalid_argument);
}

TEST(FreeView, NativeQualityRejectsInvalidStagesAndMissingScene) {
    for (auto level:{72,74,78,80})
        EXPECT_THROW((void)Camera(nlohmann::json{{"view3d_gaussian_quality",level}}),std::invalid_argument);
    EXPECT_THROW((void)Camera(nlohmann::json{{"view3d_gaussian_quality",76.5}}),std::invalid_argument);
}

TEST(FreeView, NativeExposureUsesOnlySharedStaticDepth) {
    CameraSurfaces s;
    s.width=s.height=35;
    s.grids.resize(2);
    s.sky.resize(2);
    for (int k=0;k<2;++k) {
        s.sky[k].rays=cv::Matx33f::eye();
        s.grids[k].resize(s.width*s.height);
        for (int y=0;y<s.height;++y) for (int x=0;x<s.width;++x) {
            auto& p=s.grids[k][y*s.width+x];
            p.world={40.f*x+10,40.f*y+10,10};
            p.camera_z=10;
            p.kind=SurfaceVertex::Structure;
            p.bgr=cv::Vec3b::all(k ? 130 : 85);
        }
    }
    const auto gains=nativeExposure(s);
    EXPECT_GT(gains[0],1);
    EXPECT_LT(gains[1],1);
    EXPECT_NEAR(gains[0]*gains[1],1,1.e-5);
    for (auto& p:s.grids[1]) p.camera_z=8;
    EXPECT_FLOAT_EQ(nativeExposure(s)[0],1);
    for (auto& p:s.grids[1]) {p.camera_z=10; p.kind=SurfaceVertex::Traffic;}
    EXPECT_FLOAT_EQ(nativeExposure(s)[0],1);
}

TEST(FreeView, TimedExposureMatchesFrameAndFiltersOnlyCompatibleDistantRays) {
    if (!cudaAvailable()) GTEST_SKIP();
    const auto path=std::filesystem::temp_directory_path()/"test-free-view-exposure.rvgs";
    NativeOptions opt;
    opt.environment=path.string()+".bin";
    const uint64_t times[]={100000000,200000000};
    auto write=[](auto& out,const auto& data){out.write(reinterpret_cast<const char*>(&data),sizeof(data));};
    {
        std::ofstream out(path,std::ios::binary);
        out.write("RVGS0001",8);
        const unsigned header[]={1,2,1,4},id=0;
        const float poses[]={0,0,0,1,0, 0,0,0,1,0};
        const float geometry[]={0,0,-5,.02,0,0,.02,0,.01,.99},sh[12]={};
        write(out,header); write(out,times); write(out,id); write(out,poses); write(out,geometry); write(out,sh);
    }
    auto environment=[&](bool timed,float red) {
        std::ofstream out(opt.environment,std::ios::binary);
        out.write(timed ? "RVENV002" : "RVENV001",8);
        const unsigned dims[]={2,2,2,8},empty[8]={};
        write(out,dims); write(out,times);
        for(int i=0;i<(timed ? 36 : 18);++i) write(out,i==18 ? red : 1.f);
        write(out,empty);
    };
    environment(true,3.f);
    EXPECT_THROW(loadNativeScene(path.string(),opt),std::runtime_error);
    environment(true,1.1f);
    auto renderer=loadNativeScene(path.string(),opt);
    EXPECT_TRUE(renderer->hasTimedExposure());
    MeshView m{17,17,16,65,{0,0,0},{1,0,0,0,1,0,0,0,1},{}};
    cv::Mat3b image(17,17),input(8,8,cv::Vec3b::all(100));
    cv::Mat1f depth(17,17);
    GridVertex grid[4]={};
    for(auto& cell:grid) cell.pad=9;
    NativeRefinement ref;
    ref.quality=79;
    ref.cameras=1;
    ref.temporal=true;
    ref.grid_width=ref.grid_height=2;
    ref.ground_height=1;
    auto& cam=ref.views[0];
    cam.grid=grid;
    cam.bgr=input.data;
    cam.gain=.5f;
    cam.rays[2]=cam.rays[5]=4;
    cam.rays[8]=1;
    auto sample=[&](int frame) {
        renderer->render(m,frame,times[frame],image.data,depth.ptr<float>(),false,nullptr,&ref);
        EXPECT_GT(depth(8,8),1.e20f);
        return image(8,8);
    };
    EXPECT_EQ(sample(0),cv::Vec3b::all(100));
    const auto filtered=sample(1);
    EXPECT_GT(filtered[2],100);
    EXPECT_LT(filtered[2],110);
    ref.reset=true;
    EXPECT_EQ(sample(1),cv::Vec3b(100,100,110));
    ref.reset=false;
    input.setTo(cv::Scalar::all(200));
    EXPECT_EQ(sample(1),cv::Vec3b(200,200,220));
    environment(false,1.f);
    renderer=loadNativeScene(path.string(),opt);
    EXPECT_FALSE(renderer->hasTimedExposure());
    EXPECT_EQ(sample(1),cv::Vec3b::all(100));
    std::filesystem::remove(path);
    std::filesystem::remove(opt.environment);
}

TEST(FreeView, LayeredSceneAppliesPitchToCentersAndCovariance) {
    if (!cudaAvailable()) GTEST_SKIP();
    const auto path=std::filesystem::temp_directory_path()/"test-free-view-layered.rvgs";
    auto writeScene=[&](float w,unsigned char layer){
        std::ofstream out(path,std::ios::binary);
        auto write=[&](const auto& data){ out.write(reinterpret_cast<const char*>(data),sizeof(data)); };
        out.write("RVGS0002",8);
        const unsigned header[]={1,1,2,4};
        const uint64_t times[]={123};
        const unsigned ids[]={1};
        const unsigned char types[]={0,layer};
        // 90 degrees about Y. Local X becomes -Z and the long Z axis becomes X.
        const float poses[]={0,0,0,1,0,0,0, 0,0,6,w,0,.70710678f,0};
        const float geometry[]={1,0,0,.01,0,0,.01,0,.25,.95};
        const float sh[12]={};
        write(header); write(times); write(ids); write(types); write(poses); write(geometry); write(sh);
        ASSERT_TRUE(out.good());
    };
    writeScene(1,1);
    EXPECT_THROW(loadNativeScene(path.string()),std::runtime_error);
    writeScene(.70710678f,7);
    EXPECT_THROW(loadNativeScene(path.string()),std::runtime_error);
    writeScene(.70710678f,1);
    auto renderer=loadNativeScene(path.string());
    std::filesystem::remove(path);
    MeshView m{41,41,40,65,{0,0,0},{1,0,0,0,1,0,0,0,1},{}};
    cv::Mat3b image(41,41);
    cv::Mat1f depth(41,41);
    renderer->render(m,0,123,image.data,depth.ptr<float>(),false,nullptr);
    EXPECT_NEAR(depth(20,20),5,.001);
    EXPECT_GT(image(20,24)[0],60);
    EXPECT_LT(image(24,20)[0],5);
}

TEST(FreeView, AlignedSceneInterpolatesOnlyStaticHeightAndChecksTextureCoordinates) {
    if (!cudaAvailable()) GTEST_SKIP();
    const auto path=std::filesystem::temp_directory_path()/"test-free-view-aligned.rvgs";
    const std::string atlas=path.string()+".bin";
    const uint64_t times[]={100000000,200000000};
    auto writeScene=[&](const char* version,float first,float x){
        std::ofstream out(path,std::ios::binary);
        auto write=[&](const auto& data){out.write(reinterpret_cast<const char*>(&data),sizeof(data));};
        out.write(version,8);
        const unsigned header[]={2,2,2,4},ids[]={0,1};
        const unsigned char types[]={0,1};
        const float poses[]={0,0,first,1,0,0,0, 1,0,4,1,0,0,0, x,0,2,1,0,0,0, 1,0,4,1,0,0,0};
        const float geometry[]={0,0,5,.02,0,0,.02,0,.01,.99, 0,0,0,.01,0,0,.01,0,.01,.99};
        const float sh[24]={};
        write(header); write(times); write(ids); write(types); write(poses); write(geometry); write(sh);
    };
    writeScene("RVGS0002",0,0);
    EXPECT_THROW(loadNativeScene(path.string()),std::runtime_error);
    writeScene("RVGS0003",1,0);
    EXPECT_THROW(loadNativeScene(path.string()),std::runtime_error);
    writeScene("RVGS0003",0,1);
    EXPECT_THROW(loadNativeScene(path.string()),std::runtime_error);
    writeScene("RVGS0003",0,0);
    MeshView m{41,41,40,65,{0,0,0},{1,0,0,0,1,0,0,0,1},{}};
    NativeRefinement ref;
    ref.quality=79;
    cv::Mat3b image(41,41);
    cv::Mat1f depth(41,41);
    auto draw=[&](const NativeOptions& options,int frame,int64_t motion) {
        ref.motion_ns=motion;
        loadNativeScene(path.string(),options)->render(m,frame,times[frame],image.data,depth.ptr<float>(),
                                                      false,nullptr,&ref);
        EXPECT_NEAR(depth(20,30),4,.001);
    };
    for(unsigned budget:{0u,4096u}) {
        NativeOptions opts;
        opts.static_budget=budget;
        // Optional external-camera clearance removes the nearer post, but
        // keeps the actual car even when its depth is smaller than the post's.
        ref.static_clearance=6.5f;
        draw(opts,0,0);
        EXPECT_GT(depth(20,20),1.e20f);
        ref.static_clearance=0;
        draw(opts,0,0);
        EXPECT_NEAR(depth(20,20),5,.001);
        draw(opts,0,50000000);
        EXPECT_NEAR(depth(20,20),6,.001);
        draw(opts,1,-50000000);
        EXPECT_NEAR(depth(20,20),6,.001);
        draw(opts,1,0);
        EXPECT_NEAR(depth(20,20),7,.001);
    }
    const auto plain=image.clone();
    const auto z=depth.clone();
    auto bake=[&](uint64_t stamp,float shift,unsigned short mm,unsigned offset){
        std::ofstream out(atlas,std::ios::binary);
        auto write=[&](const auto& data){out.write(reinterpret_cast<const char*>(&data),sizeof(data));};
        out.write("RVST0001",8);
        const unsigned header[]={2,2,1,72,72,2,2,1,1,4};
        const float map[]={0,0,.2},offsets[]={0,shift},elevations[4]={};
        // A surface at map Z=5 is at Z=7 in the second scan, even though
        // the training lens has not moved in map coordinates.
        const unsigned frame=0,blank[4]={};
        const float camera[]={40,0,36,0, 0,40,36,0, 0,0,1,0, 0,0,0,40};
        write(header); write(map); write(stamp); write(times[1]); write(offsets); write(elevations);
        write(frame); write(camera);
        for(int i=0;i<72*72;++i) {
            const unsigned char pixel[]={160,122,96,255};
            write(pixel); write(mm);
        }
        write(blank);
        const float plane[]={0,0,20,0,0,-1,40,0,0,0,40,0};
        const unsigned shape[]={2,2,offset};
        write(plane); write(shape); write(blank);
    };
    NativeOptions opts;
    opts.static_textures=atlas;
    bake(1,-2,5000,0);
    EXPECT_THROW(loadNativeScene(path.string(),opts),std::runtime_error);
    bake(times[0],2,5000,0);
    EXPECT_THROW(loadNativeScene(path.string(),opts),std::runtime_error);
    bake(times[0],-2,5000,2);
    EXPECT_THROW(loadNativeScene(path.string(),opts),std::runtime_error);
    bake(times[0],-2,7000,0);
    draw(opts,1,0);
    EXPECT_EQ(image(20,20),plain(20,20));
    bake(times[0],-2,5000,0);
    draw(opts,1,0);
    EXPECT_GT(image(20,20)[0],plain(20,20)[0]+10);
    EXPECT_LT(image(20,20)[2],plain(20,20)[2]-10);
    EXPECT_EQ(image(20,30),plain(20,30));
    EXPECT_LT(cv::norm(depth,z,cv::NORM_INF),1.e-5);
    std::filesystem::resize_file(atlas,std::filesystem::file_size(atlas)-1);
    EXPECT_THROW(loadNativeScene(path.string(),opts),std::runtime_error);
    std::filesystem::remove(path);
    std::filesystem::remove(atlas);
}

TEST(FreeView, AlignedSurfacesKeepForegroundAndNeverInventGeometry) {
    if (!cudaAvailable()) GTEST_SKIP();
    const auto path=std::filesystem::temp_directory_path()/"test-free-view-surfaces.rvgs";
    NativeOptions opts;
    opts.static_textures=path.string()+".bin";
    const uint64_t stamp=186000000;
    {
        std::ofstream out(path,std::ios::binary);
        auto write=[&](const auto& data){out.write(reinterpret_cast<const char*>(&data),sizeof(data));};
        out.write("RVGS0003",8);
        const unsigned header[]={2,1,2,4},ids[]={0,1};
        const unsigned char types[]={0,1};
        const float poses[]={0,0,0,1,0,0,0, 0,0,6,1,0,0,0};
        // An opaque surface and a half-transparent foreground silhouette.
        const float geometry[]={-.75,0,5,.01,0,0,.01,0,.01,.99, 0,0,0,.01,0,0,.01,0,.01,.50};
        const float sh[24]={};
        write(header); write(stamp); write(ids); write(types); write(poses); write(geometry); write(sh);
    }
    auto bake=[&](float wall_z) {
        std::ofstream out(opts.static_textures,std::ios::binary);
        auto write=[&](const auto& data){out.write(reinterpret_cast<const char*>(&data),sizeof(data));};
        out.write("RVST0001",8);
        const unsigned header[]={1,2,1,2,2,11,11,1,1,4};
        const float map[]={-5,-5,1},offset=0,elevations[121]={};
        const unsigned frame=0;
        const float camera[]={40,0,1,0, 0,40,1,0, 0,0,1,0, 0,0,0,40};
        write(header); write(map); write(stamp); write(offset); write(elevations);
        write(frame); write(camera);
        const unsigned char invalid[24]={},ground[]={200,100,60,255},wall[]={100,162,112,255};
        write(invalid);
        for(int i=0;i<121;++i) write(ground);
        const float plane[]={-1,-.25f,wall_z,0,0,1,1,0,0,0,1,0};
        const unsigned shape[]={2,2,0};
        write(plane); write(shape);
        for(int i=0;i<4;++i) write(wall);
    };
    MeshView m{41,41,40,65,{0,0,10},{1,0,0,0,-1,0,0,0,-1},{}};
    NativeRefinement ref;
    ref.quality=79;
    cv::Mat3b image(41,41);
    cv::Mat1f depth(41,41);
    cv::Mat1b transmission(41,41);
    auto draw=[&](const NativeOptions& options) {
        loadNativeScene(path.string(),options)->render(m,0,stamp,image.data,depth.ptr<float>(),false,
                                                      transmission.data,&ref);
    };
    draw({});
    const auto z=depth.clone();
    const auto foreground=image(20,14);
    // The subpixel coverage filter changes the nominal 0.5 opacity.
    const auto actor=image(20,20);
    const float t=transmission(20,20)/255.f;
    EXPECT_GT(t,.45f);
    EXPECT_LT(t,.60f);
    bake(4); // A hidden plane one metre behind the measured surface.
    draw(opts);
    EXPECT_EQ(image(20,14),foreground);
    EXPECT_EQ(image(20,30),cv::Vec3b(200,100,60));
    EXPECT_GT(depth(20,30),1.e20f);
    EXPECT_NEAR(image(20,20)[0],actor[0]+t*200,1);
    EXPECT_NEAR(image(20,20)[2],actor[2]+t*60,1);
    EXPECT_EQ(cv::norm(depth,z,cv::NORM_INF),0);
    bake(5);
    draw(opts);
    EXPECT_EQ(image(20,14),cv::Vec3b(100,162,112));
    EXPECT_EQ(cv::norm(depth,z,cv::NORM_INF),0);
    std::filesystem::remove(path);
    std::filesystem::remove(opts.static_textures);
}

TEST(FreeView, VehicleAtlasFollowsOnlyVisibleRigidSurfaceAndPreservesDepth) {
    if (!cudaAvailable()) GTEST_SKIP();
    const auto path=std::filesystem::temp_directory_path()/"test-vehicle-atlas.rvgs";
    const std::string atlas=path.string()+".bin";
    const uint64_t times[]={100000000,200000000};
    const float poses[]={0,0,0,1,0,0,0, 0,0,5,1,0,0,0, 0,0,0,1,0,0,0, 1,0,5,1,0,0,0};
    {
        std::ofstream out(path,std::ios::binary);
        auto write=[&](const auto& data){ out.write(reinterpret_cast<const char*>(data),sizeof(data)); };
        out.write("RVGS0002",8);
        const unsigned header[]={2,2,2,4},ids[]={0,1};
        const unsigned char types[]={0,1};
        const float geometry[]={0,0,20,15,0,0,15,0,.01,.95, 0,0,0,.13,0,0,.13,0,.01,.88};
        const float sh[24]={};
        write(header); write(times); write(ids); write(types); write(poses); write(geometry); write(sh);
    }
    auto bake=[&](unsigned actor,unsigned offset,unsigned short mm,unsigned char confidence,float x,
                  int panel=-1,float normal=1.f){
        std::ofstream out(atlas,std::ios::binary);
        auto write=[&](const auto& data){ out.write(reinterpret_cast<const char*>(&data),sizeof(data)); };
        out.write(panel<0 ? "RVVT0001" : "RVVT0002",8);
        const unsigned header[]={2,2,2,1,16},dims[]={actor,0,4,4,offset};
        const float camera[]={40,0,2,10, 0,40,2,10, 0,0,1,5, 0,0,-5,40, x,0,5,1,0,0,0};
        write(header);
        if(panel>=0) {
            const unsigned count[]={1,6};
            write(count);
        }
        write(times); write(dims); write(camera);
        for(int i=0;i<16;++i) {
            const unsigned char bgr[]={194,128,65,confidence};
            write(bgr); write(mm);
        }
        if(panel>=0) {
            const float planes[]={normal,0,0,1, -1,0,0,1, 0,1,0,1, 0,-1,0,1, 0,0,1,.1f, 0,0,-1,.1f};
            write(panel); write(planes);
        }
    };
    NativeOptions options;
    options.vehicle_textures=atlas;
    bake(0,0,5000,255,0);
    EXPECT_THROW(loadNativeScene(path.string(),options),std::runtime_error);
    bake(1,1,5000,255,0);
    EXPECT_THROW(loadNativeScene(path.string(),options),std::runtime_error);
    bake(1,0,5000,255,1);
    EXPECT_THROW(loadNativeScene(path.string(),options),std::runtime_error);
    MeshView m{41,41,40,65,{0,0,0},{1,0,0,0,1,0,0,0,1},{}};
    NativeRefinement ref;
    ref.quality=79;
    ref.motion_ns=50000000;
    auto sample=[&](const NativeOptions& opts,cv::Mat1f& depth){
        cv::Mat3b image(41,41);
        loadNativeScene(path.string(),opts)->render(m,0,times[0],image.data,depth.ptr<float>(),false,nullptr,&ref);
        return image;
    };
    cv::Mat1f before(41,41),after(41,41);
    const auto plain=sample({},before);
    bake(1,0,5000,255,0);
    const auto textured=sample(options,after);
    // The displayed pose is halfway to the next scan. The background contributes
    // to scene depth but must not shift the texture lookup off the car.
    EXPECT_GT(before(20,24),6);
    EXPECT_GT(textured(20,24)[0],plain(20,24)[0]+30);
    EXPECT_LT(textured(20,24)[2],plain(20,24)[2]-30);
    EXPECT_EQ(textured(20,20),plain(20,20));
    EXPECT_LT(cv::norm(before,after,cv::NORM_INF),1.e-5);
    bake(1,0,4000,255,0);
    EXPECT_EQ(cv::norm(sample(options,after),plain,cv::NORM_INF),0);
    bake(1,0,5000,0,0);
    EXPECT_EQ(cv::norm(sample(options,after),plain,cv::NORM_INF),0);
    bake(1,0,5000,255,0,0);
    EXPECT_THROW(loadNativeScene(path.string(),options),std::runtime_error);
    bake(1,0,5000,255,0,1,1.8f);
    EXPECT_THROW(loadNativeScene(path.string(),options),std::runtime_error);
    bake(1,0,5000,255,0,1);
    const auto fitted=sample(options,after);
    EXPECT_GT(fitted(20,24)[0],plain(20,24)[0]+20);
    EXPECT_EQ(fitted(20,20),plain(20,20));
    EXPECT_LT(cv::norm(before,after,cv::NORM_INF),1.e-5);
    // A new live track consuming the same recorded asset cannot see its
    // predecessor's texture history, even across sub-frame interpolation.
    options.live=true;
    auto renderer=loadNativeScene(path.string(),options);
    LiveActors live;
    live.shifts.resize(2);
    live.shifts[1].track=5;
    ref.live=&live;
    ref.temporal=true;
    ref.cameras=1;
    ref.grid_width=2; ref.grid_height=2;
    ref.ground_height=1;
    unsigned char bgr[8*8*3]={};
    GridVertex grid[4]={};
    ref.views[0].bgr=bgr;
    ref.views[0].grid=grid;
    ref.motion_ns=0;
    auto liveFrame=[&](int frame) {
        cv::Mat3b out(41,41);
        renderer->render(m,frame,times[frame],out.data,after.ptr<float>(),false,nullptr,&ref);
        return out;
    };
    const auto first=liveFrame(0);
    EXPECT_GT(first(20,20)[0],150);
    live.shifts[1].track=6;
    const auto changed=liveFrame(1);
    ref.reset=true;
    const auto reset=liveFrame(1);
    EXPECT_EQ(changed(20,28),reset(20,28));
    EXPECT_EQ(changed(20,20),reset(20,20));
    EXPECT_GT(changed(20,28)[0],150);
    ref.reset=false;
    live.shifts[1].track=-1;
    EXPECT_LT(liveFrame(1)(20,28)[0],150);
    std::filesystem::resize_file(atlas,std::filesystem::file_size(atlas)-1);
    EXPECT_THROW(loadNativeScene(path.string(),options),std::runtime_error);
    std::filesystem::remove(path);
    std::filesystem::remove(atlas);
}

TEST(FreeView, PagedLiveActorsMatchOnceAndKeepMeasuredGeometry) {
    if (!cudaAvailable()) GTEST_SKIP();
    const auto path=std::filesystem::temp_directory_path()/"test-live-pages.rvgs";
    const std::string motion=path.string()+".motion";
    {
        std::ofstream out(path,std::ios::binary);
        auto write=[&](const auto& data){ out.write(reinterpret_cast<const char*>(data),sizeof(data)); };
        out.write("RVGS0002",8);
        const unsigned header[]={3,1,3,4},ids[]={0,1,2};
        const uint64_t times[]={123};
        const unsigned char types[]={0,2,2};
        const float poses[]={0,0,0,1,0,0,0, 0,0,5,1,0,0,0, .4f,0,5,1,0,0,0};
        const float geometry[]={0,0,9,.01,0,0,.01,0,.01,.98,
                                0,0,0,.01,0,0,.01,0,.01,.98,
                                0,0,0,.01,0,0,.01,0,.01,.98};
        const float sh[36]={};
        write(header); write(times); write(ids); write(types); write(poses); write(geometry); write(sh);
    }
    auto bake=[&](uint64_t time,unsigned row){
        std::ofstream out(motion,std::ios::binary);
        auto write=[&](const auto& data){ out.write(reinterpret_cast<const char*>(&data),sizeof(data)); };
        out.write("RVART001",8);
        const unsigned dims[]={1,3,1};
        const signed char offset[]={100,0,0};
        write(dims); write(time); write(row); write(offset);
    };
    NativeOptions options;
    options.live=true;
    options.static_budget=4096;
    options.motion=motion;
    bake(124,1);
    EXPECT_THROW(loadNativeScene(path.string(),options),std::runtime_error);
    bake(123,0);
    EXPECT_THROW(loadNativeScene(path.string(),options),std::runtime_error);
    bake(123,1);
    auto renderer=loadNativeScene(path.string(),options);
    std::filesystem::remove(path);
    std::filesystem::remove(motion);
    EXPECT_THROW(renderer->match(0,124,{}),std::runtime_error);
    LiveActors live;
    live.shifts=renderer->match(0,123,{{0,0,5,0,4},{0,0,5,1,9},{3,0,5,1,11}});
    ASSERT_EQ(live.shifts.size(),3);
    EXPECT_EQ(live.shifts[1].track,9);
    EXPECT_EQ(live.shifts[2].track,-1);
    MeshView view{41,41,80,65,{0,0,0},{1,0,0,0,1,0,0,0,1},{}};
    cv::Mat3b image(41,41);
    cv::Mat1f depth(41,41);
    NativeRefinement ref;
    ref.live=&live;
    auto draw=[&] {renderer->render(view,0,123,image.data,depth.ptr<float>(),false,nullptr,&ref);};
    draw();
    EXPECT_NEAR(depth(20,24),5,.01);
    live.shifts=renderer->match(0,123,{});
    draw();
    EXPECT_NEAR(depth(20,20),9,.01);
    EXPECT_GT(depth(20,24),1.e20f);
    Points measured{{0,0,3,.08,255,0,0}};
    ref.measured=&measured;
    draw();
    EXPECT_LT(depth(20,20),7);
    EXPECT_GT(image(20,20)[2],image(20,20)[0]);
    view.eye[0]=100;
    draw();
    EXPECT_GT(depth(20,20),1.e20f);
    view.eye[0]=0;
    draw();
    EXPECT_LT(depth(20,20),7);
}

TEST(FreeView, NativeSceneDepthOrderMotionAndEmptyTiles) {
    if (!cudaAvailable()) GTEST_SKIP();
    const auto path=std::filesystem::temp_directory_path()/"test-free-view-native.rvgs";
    {
        std::ofstream out(path,std::ios::binary);
        auto write=[&](const auto& data){ out.write(reinterpret_cast<const char*>(data),sizeof(data)); };
        out.write("RVGS0001",8);
        const unsigned header[]={2,2,2,4};
        const uint64_t times[]={111,222};
        const unsigned ids[]={0,1};
        const float poses[]={0,0,0,1,0, 0,0,0,1,0, 0,0,0,1,0, 0,0,0,0,0};
        // Far blue, then near red. The red instance disappears in frame 1.
        const float geometry[]={0,0,8,.04,0,0,.04,0,.04,.9, 0,0,4,.04,0,0,.04,0,.04,.8};
        float sh[24]={};
        sh[0]=sh[1]=sh[13]=sh[14]=-1.77245385f;
        sh[2]=sh[12]=1.77245385f;
        write(header); write(times); write(ids); write(poses); write(geometry); write(sh);
        ASSERT_TRUE(out.good());
    }
    auto renderer=loadNativeScene(path.string());
    std::filesystem::remove(path);
    MeshView m{35,33,30,65,{0,0,0},{1,0,0,0,1,0,0,0,1},{}};
    cv::Mat3b image(m.height,m.width);
    cv::Mat1f depth(m.height,m.width);
    cv::Mat1b residual(m.height,m.width);
    auto draw=[&](int frame,uint64_t stamp,bool bg=false) {
        renderer->render(m,frame,stamp,image.data,depth.ptr<float>(),bg,residual.data);
    };
    EXPECT_THROW(draw(0,222),std::runtime_error);
    EXPECT_THROW(draw(2,111),std::runtime_error);
    draw(0,111);
    EXPECT_NEAR(residual(16,17),5,1);
    EXPECT_EQ(residual(0,0),255);
    EXPECT_NEAR(image(16,17)[2],204,1);
    EXPECT_NEAR(image(16,17)[0],46,1);
    EXPECT_NEAR(depth(16,17),(4*.8+8*.18)/.98,.001);
    EXPECT_GT(depth(0,0),1.e20f);
    draw(1,222);
    EXPECT_NEAR(image(16,17)[0],230,1);
    EXPECT_NEAR(depth(16,17),8,.001);
    // A valid green road texture only affects static, matching depth. The
    // moving instance must never receive road paint or drift when it vanishes.
    cv::Mat4b road(80,80,cv::Vec4b(0,255,0,1));
    NativeRefinement ref;
    ref.road=road.data; ref.width=80; ref.height=80;
    ref.inverse[2]=5; ref.inverse[5]=5; ref.inverse[8]=.125f;
    auto refine=[&](int frame) {
        renderer->render(m,frame,frame ? 222 : 111,image.data,depth.ptr<float>(),false,residual.data,&ref);
    };
    refine(1);
    EXPECT_GT(image(16,17)[1],180);
    EXPECT_NEAR(depth(16,17),8,.001);
    EXPECT_NEAR(residual(16,17),26,1);
    road.setTo(cv::Scalar(0,255,0,0));
    refine(1);
    EXPECT_EQ(image(16,17)[1],0);
    road.setTo(cv::Scalar(0,255,0,1));
    ref.inverse[8]=.2f;
    refine(1);
    EXPECT_EQ(image(16,17)[1],0);
    ref.motion_ns=50;
    ref.inverse[8]=1.f/((4*.8f+8*.18f)/.98f);
    ref.inverse[2]=ref.inverse[5]=40*ref.inverse[8];
    refine(0);
    EXPECT_EQ(image(16,17)[1],0);
    EXPECT_NEAR(image(16,17)[2],204,1);
    // The same ray sees blue static geometry in frame 1 and a red actor in frame 0.
    ref={};
    ref.quality=74;
    ref.grid_width=ref.grid_height=40;
    ref.cameras=1;
    ref.ground_height=3;
    std::vector<GridVertex> cells(1600);
    cv::Mat3b photo(160,160,cv::Vec3b(230,44,25));
    auto& c=ref.views[0];
    c.grid=cells.data(); c.bgr=photo.data;
    c.rays[0]=c.rays[4]=50;
    c.rays[2]=c.rays[5]=80;
    c.rays[8]=1;
    for (auto& p:cells) {p.camera_z=8; p.pad=SurfaceVertex::Structure;}
    refine(1);
    EXPECT_GT(image(16,17)[1],15);
    EXPECT_NEAR(depth(16,17),8,.001);
    for (auto& p:cells) p.camera_z=3;
    refine(1);
    EXPECT_EQ(image(16,17)[1],0);
    for (auto& p:cells) {p.camera_z=(4*.8f+8*.18f)/.98f; p.pad=SurfaceVertex::Traffic;}
    photo.setTo(cv::Scalar(45,45,204));
    refine(0);
    EXPECT_EQ(image(16,17)[1],0);
    ref.quality=75;
    refine(0);
    EXPECT_GT(image(16,17)[1],10);
    ref.quality=76;
    for (auto& p:cells) {p.camera_z=0; p.pad=SurfaceVertex::Sky;}
    photo.setTo(cv::Scalar(151,160,180));
    refine(1);
    EXPECT_EQ(image(0,0),cv::Vec3b(151,160,180));
    EXPECT_GT(depth(0,0),1.e20f);
    ref.quality=77;
    refine(1);
    EXPECT_GT(residual(16,17),26);
    EXPECT_NEAR(depth(16,17),8,.001);
    ref.cameras=7;
    EXPECT_THROW(refine(1),std::runtime_error);

    m.eye[0]=100;
    image.setTo(cv::Scalar(11,22,33));
    depth.setTo(12);
    draw(0,111,true);
    EXPECT_EQ(image(16,17),cv::Vec3b(11,22,33));
    EXPECT_EQ(depth(16,17),12);
    draw(0,111);
    EXPECT_EQ(cv::countNonZero(image.reshape(1)),0);
    EXPECT_GT(depth(16,17),1.e20f);
}

TEST(FreeView, NativeHistoryRejectsDiscontinuitiesAndPreservesFacadeDepth) {
    if (!cudaAvailable()) GTEST_SKIP();
    const auto path=std::filesystem::temp_directory_path()/"test-free-view-history.rvgs";
    {
        std::ofstream out(path,std::ios::binary);
        auto write=[&](const auto& data){ out.write(reinterpret_cast<const char*>(data),sizeof(data)); };
        out.write("RVGS0001",8);
        const unsigned header[]={1,4,1,4};
        const uint64_t times[]={100000000,200000000,300000000,900000000};
        const unsigned ids[]={0};
        const float poses[]={0,0,0,1,0, 0,0,0,1,0, 0,0,0,1,0, 0,0,0,1,0};
        const float geometry[]={0,0,8,16,0,0,16,0,.04,.995};
        const float sh[12]={};
        write(header); write(times); write(ids); write(poses); write(geometry); write(sh);
        ASSERT_TRUE(out.good());
    }
    auto renderer=loadNativeScene(path.string());
    NativeOptions options;
    options.texture_history=true;
    auto textured=loadNativeScene(path.string(),options);
    std::filesystem::remove(path);
    MeshView m{41,41,40,65,{0,0,0},{1,0,0,0,1,0,0,0,1},{}};
    cv::Mat3b image(41,41),photo(160,160);
    cv::Mat1f depth(41,41);
    NativeRefinement ref;
    ref.quality=78;
    ref.cameras=1;
    ref.grid_width=ref.grid_height=40;
    ref.ground_height=3;
    std::vector<GridVertex> grid(1600);
    for(auto& p:grid) {p.camera_z=8; p.pad=SurfaceVertex::Structure;}
    auto& c=ref.views[0];
    c.grid=grid.data(); c.bgr=photo.data;
    c.rays[0]=c.rays[4]=40;
    c.rays[2]=c.rays[5]=80;
    c.rays[8]=1;
    auto center=[&](int frame) {
        const auto stamp=frame==3 ? 900000000 : (frame+1)*100000000;
        renderer->render(m,frame,stamp,image.data,depth.ptr<float>(),false,nullptr,&ref);
        EXPECT_NEAR(depth(20,20),8,.001);
        return int(image(20,20)[0]);
    };
    photo.setTo(cv::Scalar::all(148));
    const int bright=center(1);
    ref.temporal=true;
    auto dark=[&](int frame) {
        photo.setTo(cv::Scalar::all(108));
        const int value=center(frame);
        photo.setTo(cv::Scalar::all(148));
        return value;
    };
    const int dim=dark(0),mixed=center(1);
    EXPECT_GT(mixed,dim);
    EXPECT_LT(mixed,bright);
    EXPECT_EQ(dark(0),dim); // rewind
    EXPECT_EQ(center(2),bright); // skipped frame
    // The display clock may render the same observation more than once.
    // Its history influence must be smaller than across two observations.
    const int repeated=dark(2);
    EXPECT_GT(repeated,dim);
    EXPECT_LT(repeated-dim,mixed-dim);
    EXPECT_EQ(center(3),bright); // time gap
    dark(0);
    ref.reset=true;
    EXPECT_EQ(center(1),bright);
    ref.reset=false;
    dark(0);
    ref.pose_source=1;
    EXPECT_EQ(center(1),bright);
    ref.temporal=false;
    // Central local contrast is recovered only within a consistent wall.
    photo.setTo(cv::Scalar::all(128));
    photo(80,80)=cv::Vec3b::all(148);
    const int base=center(0);
    ref.quality=79;
    EXPECT_GT(center(0),base);
    for(auto& p:grid) p.pad=SurfaceVertex::Smooth;
    EXPECT_EQ(center(0),base);
    renderer=textured;
    auto remember=[&](int frame) {
        photo(80,80)=cv::Vec3b::all(148);
        center(frame);
        photo.setTo(cv::Scalar::all(128));
    };
    remember(0);
    ref.upload_id=2;
    const int transferred=center(1);
    EXPECT_EQ(center(1),transferred);
    ref.reset=true;
    const int cleared=center(1);
    EXPECT_GT(transferred,cleared);
    ref.reset=false;
    ref.upload_id=0;
    for(auto& p:grid) p.pad=SurfaceVertex::Traffic;
    remember(0);
    for(auto& p:grid) p.pad=SurfaceVertex::Smooth;
    EXPECT_EQ(center(1),cleared);
    grid[20*40+19].camera_z=4;
    remember(0);
    grid[20*40+19].camera_z=8;
    EXPECT_EQ(center(1),cleared);
    remember(0);
    ++ref.pose_source;
    EXPECT_EQ(center(1),cleared);
    remember(2);
    EXPECT_EQ(center(3),cleared);
    remember(2);
    EXPECT_EQ(center(0),cleared);
    ref.quality=80;
    EXPECT_THROW(center(0),std::runtime_error);
}

TEST(FreeView, NativeInstanceUsesAdjacentPosesOnlyWithinRecording) {
    if (!cudaAvailable()) GTEST_SKIP();
    const auto path=std::filesystem::temp_directory_path()/"test-free-view-native-motion.rvgs";
    {
        std::ofstream out(path,std::ios::binary);
        auto write=[&](const auto& data){ out.write(reinterpret_cast<const char*>(data),sizeof(data)); };
        out.write("RVGS0001",8);
        const unsigned header[]={1,3,2,4};
        const uint64_t times[]={100000000,200000000,900000000};
        const unsigned ids[]={1};
        const float poses[]={0,0,0,1,0, -1,0,0,1,0, 0,0,0,1,0, 1,0,0,1,0,
                             0,0,0,1,0, -1,0,0,1,0};
        const float geometry[]={0,0,5,.01,0,0,.01,0,.01,.95};
        const float sh[12]={};
        write(header); write(times); write(ids); write(poses); write(geometry); write(sh);
        ASSERT_TRUE(out.good());
    }
    auto renderer=loadNativeScene(path.string());
    std::filesystem::remove(path);
    MeshView m{41,41,40,65,{0,0,0},{1,0,0,0,1,0,0,0,1},{}};
    cv::Mat3b image(41,41);
    cv::Mat1f depth(41,41);
    auto center=[&](int frame,int64_t delta) {
        NativeRefinement ref;
        ref.motion_ns=delta;
        renderer->render(m,frame,frame ? 200000000 : 100000000,image.data,depth.ptr<float>(),false,nullptr,&ref);
        cv::Point maximum;
        cv::minMaxLoc(image.reshape(1),nullptr,nullptr,nullptr,&maximum);
        return maximum.x/3;
    };
    EXPECT_EQ(center(0,0),12);
    EXPECT_EQ(center(0,-50000000),12);
    EXPECT_EQ(center(0,50000000),20);
    EXPECT_EQ(center(1,-50000000),20);
    EXPECT_EQ(center(1,50000000),28);
}

TEST(FreeView, StaticNeuralLayerRespectsLiveDepthAndTrackedSilhouettes) {
    cv::Mat img(8,8,CV_8UC3,cv::Scalar::all(50));
    cv::Mat rgba(8,8,CV_8UC4,cv::Scalar(130,130,130,255));
    cv::Mat1w z(8,8,uint16_t(6000));
    cv::Mat1f depth(8,8,1.e30f),tracks(8,8,1.e30f);
    tracks(0,0)=8;
    depth(0,1)=4;
    depth(0,2)=6;
    rgba.at<cv::Vec4b>(0,3)[3]=90;
    auto stats=blendNeuralLayer(rgba,z,tracks,img,depth);
    EXPECT_EQ(stats.filled,60);
    EXPECT_EQ(stats.stabilized,1);
    EXPECT_EQ(img.at<cv::Vec3b>(0,0)[0],50);
    EXPECT_EQ(img.at<cv::Vec3b>(0,1)[0],50);
    EXPECT_GT(img.at<cv::Vec3b>(0,2)[0],50);
    EXPECT_EQ(img.at<cv::Vec3b>(0,3)[0],50);
    EXPECT_FLOAT_EQ(depth(1,1),6.f);
    EXPECT_GT(depth(0,0),1.e20f);
    EXPECT_THROW(blendNeuralLayer(rgba,{},tracks,img,depth),std::runtime_error);
}

TEST(FreeView, VirtualViewSwitchAndMatchedCameraGuard) {
    Camera camera(nlohmann::json::object());
    camera.key('v');
    EXPECT_TRUE(camera.virtual_view);
    EXPECT_EQ(camera.virtual_layers,Layers::All);
    camera.key('p');
    EXPECT_EQ(camera.virtual_layers,Layers::Path);
    EXPECT_EQ(camera.layers,Layers::Off);
    camera.key('v');
    EXPECT_FALSE(camera.virtual_view);
    EXPECT_THROW(Camera(nlohmann::json({{"view3d_render_hz",30},{"view3d_neural_layers","tmp"}})),
                 std::invalid_argument);
    Perception data;
    cv::Mat img(9,9,CV_8UC3,cv::Scalar::all(0));
    MeshView m{9,9,6,100,{0,0,0},{0,-1,0,0,0,1,1,0,0},{}};
    const auto depth=virtualGround(data,m,img);
    EXPECT_NEAR(depth(7,4),3.68f,.001f);
    EXPECT_GT(depth(2,4),1.e20f);
}

TEST(FreeView, FrameTimingsRoundUpAndCountSlowFrames) {
    using namespace std::chrono;
    FrameTimes times;
    EXPECT_DOUBLE_EQ(times.p95ms(),0.);
    for(int i=0;i<19;++i) times.observe(microseconds(12345));
    times.observe(milliseconds(300));
    EXPECT_DOUBLE_EQ(times.p95ms(),12.4);
    times.observe(milliseconds(201));
    EXPECT_TRUE(std::isinf(times.p95ms()));
}

TEST(FreeView, DisplayLagAndCameraPredictionAreBounded) {
    using namespace std::chrono;
    DisplayLag lag;
    EXPECT_EQ(lag.observe(milliseconds(90),milliseconds(145)),milliseconds(104));
    EXPECT_EQ(lag.observe(milliseconds(250),milliseconds(145)),milliseconds(110));
    auto a=std::make_shared<Scene>(),b=std::make_shared<Scene>();
    a->pose.frame_id=7; b->pose.frame_id=8; b->upload_id=8;
    b->pose.ego_x=1; b->sample_time=RenderClock::time_point{}+milliseconds(100);
    History h{a,b};
    Scene out=*b;
    EXPECT_TRUE(coastCamera(out,h,b->sample_time+milliseconds(50)));
    EXPECT_FLOAT_EQ(out.pose.ego_x,1.5f);
    EXPECT_EQ(out.motion_ns,50000000);
    EXPECT_FLOAT_EQ(b->pose.ego_x,1.f);
    EXPECT_FALSE(coastCamera(out,h,b->sample_time+milliseconds(90)));
    b->reset_map=true;
    EXPECT_FALSE(coastCamera(out,h,b->sample_time+milliseconds(50)));
}


TEST(FreeView, CudaMultiviewBatchParityWithPartialWarpBlock) {
    if (!cudaAvailable()) GTEST_SKIP();
    auto path=std::filesystem::path(__FILE__).parent_path().parent_path().parent_path().parent_path()/
        "assets/reality/multiview.json";
    std::ifstream input(path);
    auto model=nlohmann::json::parse(input);
    SceneDecoder network(model);
    auto device=network.device();
    DecoderBatch::Row rows[7]{};
    DecoderBatch::Result out[7]{};
    auto data=model["check"]["features"].get<std::array<float,64>>();
    for (int i=0;i<7;++i) {
        std::copy(data.begin(),data.end(),rows[i].begin()+8);
        for (int k=0;k<4;++k) rows[i][35+12*k]=i>k;
    }
    DecoderBatch batch[]={{rows,out,2},{nullptr,nullptr,0},{rows+2,out+2,5}};
    for (int run=0;run<2;++run) {
        EXPECT_GE(device->infer(batch,3),0);
        for (int i=0;i<7;++i) {
            auto ref=network.predict(rows[i].data()+8);
            for (int j=0;j<11;++j) EXPECT_NEAR(ref[j],out[i][j],.0001f);
        }
    }
    DecoderBatch bad{nullptr,out,1};
    EXPECT_THROW(device->infer(&bad,1),std::invalid_argument);
}


TEST(FreeView, TileRasterMatchesAtomicAndPreservesOverflow) {
    if (!cudaAvailable()) GTEST_SKIP();
    MeshView view{};
    view.width=101; view.height=83; view.focal=70; view.far_plane=40;
    view.axes[0]=view.axes[4]=view.axes[8]=1;
    GridVertex grid[4]{};
    const void* grids[]={grid};
    TextureInput tx{grids,1,2,2,nullptr,0,0,true};
    RasterTimings timing{};
    tx.timings=&timing;
    cv::Size size(view.width,view.height);
    cv::Mat3b a(size),b(size);
    cv::Mat1b ma(size),mb(size);
    cv::Mat1f za(size),zb(size);
    for (int count:{13,301}) {
        Points pts;
        for (int i=0;i<count;++i)
            pts.push_back(Splat{.001f*(i%13),.03f,5.f+.02f*(i%3),.09f,uchar(i%250),32,60});
        tx.tiled=false;
        ASSERT_TRUE(rasterCuda(pts.data(),pts.size(),view,&tx,0,a.data,za.ptr<float>(),ma.data));
        tx.tiled=true;
        ASSERT_TRUE(rasterCuda(pts.data(),pts.size(),view,&tx,0,b.data,zb.ptr<float>(),mb.data));
        EXPECT_TRUE(timing.tiled);
        EXPECT_EQ(timing.overflow_tiles>0,count>256);
        EXPECT_LT(za(41,50),6.f);
        EXPECT_LE(cv::norm(a,b,cv::NORM_INF),1);
        EXPECT_EQ(cv::norm(ma,mb,cv::NORM_INF),0);
        EXPECT_EQ(cv::norm(za,zb,cv::NORM_INF),0);
    }
}


TEST(FreeView, LaserBracketsRequireMeasuredEndpointsAndImageContinuity) {
    cv::Mat1f anchors(5,9,0.f);
    anchors(2,1)=anchors(2,5)=10;
    cv::Mat1b live=anchors>0;
    cv::Mat1f inv(5,9,1.f/11.f);
    cv::Mat3b rgb(5,9,cv::Vec3b::all(60));
    EXPECT_EQ(anchorSurface(inv,anchors,live,rgb),5u);
    EXPECT_GT(inv(2,3),1.f/11);
    EXPECT_LT(inv(2,3),.1f);
    EXPECT_FLOAT_EQ(inv(1,3),1.f/11);
    inv.setTo(1.f/11);
    rgb(2,3)=cv::Vec3b::all(240);
    EXPECT_EQ(anchorSurface(inv,anchors,live,rgb),2u);
    EXPECT_FLOAT_EQ(inv(2,3),1.f/11);
    live(2,5)=0;
    EXPECT_EQ(anchorSurface(inv,anchors,live,rgb),0u);
}
TEST(FreeView, LaserBracketsDoNotGrowAcrossDepthEdges) {
    cv::Mat1f anchors(9,5,0.f);
    anchors(1,2)=6; anchors(7,2)=10;
    cv::Mat1b live=anchors>0;
    cv::Mat1f inv(9,5,1.f/6.3f);
    cv::Mat3b rgb(9,5,cv::Vec3b::all(60));
    EXPECT_EQ(anchorSurface(inv,anchors,live,rgb),0u);
    anchors(7,2)=6;
    inv(3,2)=.25f;
    EXPECT_EQ(anchorSurface(inv,anchors,live,rgb),2u);
    EXPECT_FLOAT_EQ(inv(3,2),.25f);
    EXPECT_FLOAT_EQ(inv(4,2),1.f/6.3f);
}


TEST(FreeView, ResidualsNeedSupportAndRespectColourAndRange) {
    cv::Mat1f anchors(9,9,0.f), inv(9,9,.08f);
    anchors(3,3)=10;
    cv::Mat1b live=anchors>0;
    cv::Mat3b rgb(9,9,cv::Vec3b::all(45));
    EXPECT_EQ(anchorSurface(inv,anchors,live,rgb),0u);
    anchors(3,4)=10;
    live(3,4)=255;
    rgb(4,3)=cv::Vec3b::all(230);
    inv(4,4)=.15f;
    EXPECT_GT(anchorSurface(inv,anchors,live,rgb),2u);
    EXPECT_GT(inv(2,3),.08f);
    EXPECT_FLOAT_EQ(inv(4,3),.08f);
    EXPECT_FLOAT_EQ(inv(4,4),.15f);
    EXPECT_FLOAT_EQ(inv(8,8),.08f);
}


TEST(FreeView, HistoryRaysPreferSupportedBackgroundAndRejectOneSidedHoles) {
    cv::Mat1f z(11,11,1.e30f);
    z(5,4)=4; z(5,8)=15;
    EXPECT_FALSE(gapRay(z,5,5,4).z);
    z(8,5)=15;
    z(4,5)=4;
    EXPECT_NEAR(gapRay(z,5,5,4).z,15.f,.0001f);
}
TEST(FreeView, InverseWarpUsesObservedBgrAndRejectsMaskedSourceAndTarget) {
    CameraSurfaces s;
    auto frame=std::make_shared<TextureFrame>();
    frame->forward={0,0,1};
    frame->eye={0,0,0};
    frame->project_rays=cv::Matx33f(16,0,16,0,16,16,0,0,1);
    frame->pixels=cv::Mat3b(32,32,cv::Vec3b(55,81,90));
    frame->grid.resize(64);
    for (auto& p:frame->grid) p.camera_z=10;
    s.candidates.push_back(frame);
    cv::Mat1f z(11,11,10.f),mask(11,11,1.e30f);
    z(5,5)=1.e30f;
    cv::Mat3b image(11,11,cv::Vec3b(66,70,90));
    MeshView view{};
    view.width=view.height=11; view.focal=16;
    view.axes[0]=view.axes[4]=view.axes[8]=1;
    auto sample=[&]{return resolveDisocclusions(s,view,z,mask,image);};
    EXPECT_EQ(sample(),1);
    EXPECT_EQ(image(5,5),cv::Vec3b(55,81,90));
    EXPECT_GT(z(5,5),1.e20f);
    mask(5,5)=7;
    EXPECT_EQ(sample(),0);
    mask(5,5)=1.e30f;
    auto& corner=frame->grid[3*8+3];
    corner.camera_z=0;
    EXPECT_EQ(sample(),0);
    corner.camera_z=7;
    EXPECT_EQ(sample(),0);
    corner.camera_z=10;
    corner.kind=SurfaceVertex::Traffic;
    EXPECT_EQ(sample(),0);
}

TEST(FreeView, GaussianHeadShapeAndBoundedCorrections) {
    auto layer=[](int a,int b) {
        return nlohmann::json{{"weight",std::vector<std::vector<float>>(b,std::vector<float>(a))},
                              {"bias",std::vector<float>(b)}};
    };
    nlohmann::json model={{"format","rv-gs-12-16-3-v1"},{"layers",{layer(12,16),layer(16,3)}}};
    model["layers"][1]["bias"][2]=10;
    GaussianHead head(model);
    float x[12]{};
    auto out=head.predict(x);
    EXPECT_NEAR(out[0],.5f,.0001);
    EXPECT_NEAR(out[1],1.1f,.0001);
    Splat p{1,2,3,.1f,20,30,40};
    head.apply(p,x,{0,0,1},true);
    EXPECT_FLOAT_EQ(p.z,3);
    head.apply(p,x,{0,0,1},false);
    EXPECT_NEAR(p.z,2.925f,.0001);
    model["layers"][0]["weight"][1]=false;
    EXPECT_THROW((void)GaussianHead(model),std::invalid_argument);
}
TEST(FreeView, VehicleWheelMotionUsesSignedTravel) {
    VehicleMotion wheels;
    wheels.update(0,0,0);
    wheels.update(.35,0,.02);
    EXPECT_NEAR(wheels.roll,1,.001);
    EXPECT_GT(wheels.steer,0);
    wheels.update(0,0,0);
    EXPECT_NEAR(wheels.roll,0,.001);
}
TEST(FreeView, LayerBoundariesAndGround) {
    EXPECT_TRUE(badBridge(9,9.3,3,600,2,3,2));
    EXPECT_FALSE(badBridge(9,9.3,6,600,1,1,1));
    EXPECT_TRUE(badBridge(36,37,3,600,1,4,4));
}
TEST(FreeView, TemporalMasksRejectOcclusionMotionAndDiscontinuity) {
    TemporalResolve state;
    MeshView view{8,8,8,100,{}, {1,0,0,0,1,0,0,0,1},{}};
    cv::Mat img(8,8,CV_8UC3,cv::Scalar::all(100));
    cv::Mat1f depth(8,8,5.f),mask(8,8,1.e30f);
    mask(1,1)=4;
    state.resolve(view,img,depth,mask,0,0);
    img.setTo(cv::Scalar::all(110));
    depth(2,2)=3;
    mask(1,1)=1.e30f;
    mask(3,3)=4;
    state.resolve(view,img,depth,mask,1,0);
    EXPECT_LT(img.at<cv::Vec3b>(0,0)[0],110);
    for(int i:{1,2,3}) EXPECT_EQ(img.at<cv::Vec3b>(i,i)[0],110);
    img.setTo(cv::Scalar::all(115));
    state.resolve(view,img,depth,mask,5,0);
    EXPECT_EQ(img.at<cv::Vec3b>(0,0)[0],115);
}

TEST(FreeView, DirectionalColourUsesViewpointAndRejectsOutliers) {
    DirectionalFit fit;
    fit.observe({-.6f,0,-.8f},{100,100,90});
    fit.observe({0,0,-1},{100,100,100});
    fit.observe({.6f,0,-.8f},{100,100,110});
    fit.observe({0,0,-1},{255,255,255});
    Splat point{0,0,10,.1f,0,0,0};
    fit.finish(point);
    ASSERT_EQ(point.dense_support,3);
    EXPECT_EQ(point.r,100);
    EXPECT_GT(point.sh[0],0);
    MeshView view{};
    view.width=961; view.height=541; view.focal=500; view.far_plane=50;
    view.axes[0]=view.axes[4]=view.axes[8]=1;
    Projected left{}, right{};
    view.eye[0]=-5;
    ASSERT_TRUE(projectSplat(point,view,true,left));
    view.eye[0]=5;
    ASSERT_TRUE(projectSplat(point,view,true,right));
    EXPECT_LT(left.r,right.r);
    EXPECT_EQ(left.b,right.b);
    EXPECT_EQ(left.g,right.g);
    EXPECT_LE(right.r,112);
}

TEST(FreeView, DenseSamplesRequireSupportAndRespectBudget) {
    DenseSplats dense;
    CameraSurfaces surfaces;
    surfaces.width=surfaces.height=16;
    surfaces.plane={0,0,-1.84f};
    surfaces.grids.resize(1);
    for (int y=0;y<16;++y) for (int x=0;x<16;++x)
        surfaces.grids[0].push_back({{3+x*.05f,2+y*.05f,5},5,{80,100,110}});
    core::CameraColorObservation cam;
    cam.projection={400,0,0,-1200,0,400,0,-800,0,0,1,0};
    core::EgoPosePacket pose;
    pose.valid=true;
    EXPECT_TRUE(dense.build(surfaces,{cam},{},pose,{},2,5).empty());
    ++pose.frame_id;
    auto layer=dense.build(surfaces,{cam},{{3,2,5,1}},pose,{},2,5);
    ASSERT_EQ(layer.size(),2u);
    EXPECT_EQ(layer[0].r,110);
    EXPECT_GT(layer[0].dense_support,1);
    core::Detection box{};
    box.x=3; box.y=2; box.z=5; box.l=box.w=box.h=3;
    ++pose.frame_id;
    EXPECT_TRUE(dense.build(surfaces,{cam},{{3,2,5,1}},pose,{box},2,5).empty());
    pose.reset_map=true;
    ++pose.frame_id;
    layer=dense.build(surfaces,{cam},{{3,2,5,1}},pose,{},2,5);
    ASSERT_EQ(layer.size(),2u);
    EXPECT_EQ(layer[0].dense_support,1);
    surfaces.version=50;
    pose.reset_map=false;
    ++pose.frame_id;
    pose.timestamp_ns=100000000;
    layer=dense.build(surfaces,{cam},{{3,2,5,1}},pose,{},2,5);
    ASSERT_EQ(layer.size(),2u);
    EXPECT_GT(layer[0].dense_support,1);
    for (uint64_t stamp:{900000000,600000000}) {
        ++pose.frame_id;
        pose.timestamp_ns=stamp;
        layer=dense.build(surfaces,{cam},{{3,2,5,1}},pose,{},2,5);
        ASSERT_EQ(layer.size(),2u);
        EXPECT_EQ(layer[0].dense_support,1);
    }
}

TEST(FreeView, CameraOrbitAndWorldAnchor) {
    Camera cam({{"view3d_mode","orbit"},{"view3d_distance",10},{"view3d_elevation",0},
                {"view3d_orbit_dps",90}});
    core::TemporalOccupancyPacket pose;
    pose.ego_x=7; pose.ego_y=2; pose.ego_yaw=CV_PI/2;
    auto v=cam.world(pose);
    EXPECT_NEAR(v.view_pos[0],7,1e-5);
    EXPECT_NEAR(v.view_pos[1],-8,1e-5);
    cam.advance(1);
    EXPECT_NEAR(cam.world(pose).view_pos[0],17,1e-5);
    cam.follow=false;
    EXPECT_NEAR(cam.world(pose).view_target[0],0,1e-5);
    cam.key('t');
    EXPECT_GT(cam.world(pose).view_pos[2],8);
    cam.key('f');
    EXPECT_TRUE(cam.follow);
    EXPECT_FALSE(cam.rotating);
}

TEST(FreeView, MousePanRotateZoomAndKeyMotion) {
    Controls c{Camera(nlohmann::json::object())};
    Controls::mouse(cv::EVENT_LBUTTONDOWN,10,10,0,&c);
    Controls::mouse(cv::EVENT_MOUSEMOVE,50,40,cv::EVENT_FLAG_LBUTTON,&c);
    EXPECT_NEAR(c.camera.azimuth,168,1e-4);
    EXPECT_NEAR(c.camera.elevation,44,1e-4);
    Controls::mouse(cv::EVENT_MOUSEMOVE,70,42,cv::EVENT_FLAG_RBUTTON,&c);
    EXPECT_NE(c.camera.target[0],0);
    Controls::mouse(cv::EVENT_MOUSEWHEEL,0,0,120<<16,&c);
    EXPECT_LT(c.camera.distance,16);
    c.camera.zoom(1000);
    EXPECT_FLOAT_EQ(c.camera.distance,1);
    c.camera.zoom(-1000);
    EXPECT_FLOAT_EQ(c.camera.distance,500);
    const auto old=c.camera.target;
    for (char k:std::string("wasdqe")) c.camera.key(k);
    EXPECT_LT(cv::norm(c.camera.target-old),1e-4);
}

TEST(FreeView, RejectInvalidConfig) {
    EXPECT_THROW(Camera(nlohmann::json{{"view3d_mode","invalid"}}),std::invalid_argument);
    EXPECT_THROW(Camera(nlohmann::json{{"view3d_target",{1,2}}}),std::invalid_argument);
    EXPECT_THROW(Camera(nlohmann::json{{"render3d_width",-1}}),std::invalid_argument);
    EXPECT_THROW(core::NodeFactory::instance().create("free_view_visualizer",
                 {{"video_path_3d","test.mp4"},{"video_fps",0}}),std::invalid_argument);
    MapOptions bad; bad.voxel=0;
    EXPECT_THROW((void)GaussianMap(bad),std::invalid_argument);
}

TEST(FreeView, SemanticOccupancyMapDoesNotNeedCameras) {
    auto& factory=core::NodeFactory::instance();
    nlohmann::json params={{"geometry_source","occupancy"},{"semantic_only",true}};
    auto node=factory.create("gaussian_map",params);
    ASSERT_TRUE(node);
    ASSERT_TRUE(node->start());
    node->stop();
    params["textured_surfaces"]=true;
    EXPECT_THROW(factory.create("gaussian_map",params),std::invalid_argument);
    params["textured_surfaces"]=false;
    params["depth_engine"]="depth.plan";
    EXPECT_THROW(factory.create("gaussian_map",params),std::invalid_argument);

    core::OccupancyPacket grid;
    grid.width=grid.height=grid.depth=3;
    grid.classes.assign(grid.cellCount(),9);
    const auto road=occupancySurface(grid);
    ASSERT_EQ(road.size(),26u);
    EXPECT_GT(road.front().g,road.front().r);
    grid.classes[0]=1;
    const auto obstacle=occupancySurface(grid);
    ASSERT_EQ(obstacle.size(),26u);
    EXPECT_GT(obstacle.front().r,obstacle.front().g);
    grid.classes.pop_back();
    EXPECT_THROW(occupancySurface(grid),std::invalid_argument);
}

TEST(FreeView, SurfaceExtractionAndPalette) {
    core::TemporalOccupancySnapshot s;
    s.width=s.height=s.depth=3;
    s.classes.assign(27,1);
    auto pts=surfacePoints(s);
    ASSERT_EQ(pts->size(),26u);
    EXPECT_EQ(pts->front().r,temporalMapSemanticColors()[1][2]);
    s.rgb.assign(81,42); s.color_valid.assign(27,1);
    EXPECT_EQ(surfacePoints(s)->front().g,42);
    s.classes.pop_back();
    EXPECT_TRUE(surfacePoints(s)->empty());
}

TEST(FreeView, ProjectionOcclusionAndColor) {
    core::CameraColorObservation camera;
    const uint8_t rgb[]={255,42,77,0,1,2};
    camera.width=2; camera.height=1; camera.rgb=rgb;
    camera.projection={1,0,0,0, 0,1,0,0, 0,0,1,0};
    std::vector<core::PointXYZI> cloud{{0,0,3,1},{0,0,2,1},{0,0,-1,1},{2,0,2,1}};
    auto pts=colorCloud(cloud,{camera},.1f);
    ASSERT_EQ(pts.size(),2u);
    EXPECT_EQ(pts[0].r,255);
    EXPECT_EQ(pts[0].z,2);
    EXPECT_EQ(pts[1].b,2);
}

TEST(FreeView, StaticPoseVoxelExpiryAndReset) {
    MapOptions cfg; cfg.history=2;
    GaussianMap map(cfg);
    core::EgoPosePacket p; p.valid=true; p.transform[3]=5;
    auto pts=map.update({{1.01f,0,0,.1f,1,2,3},{1.02f,0,0,.1f,10,20,30}},p,{});
    ASSERT_EQ(pts.size(),1u);
    EXPECT_NEAR(pts.front().x,6.02,1e-4);
    EXPECT_EQ(pts.front().r,10);
    p.frame_id=1;
    EXPECT_EQ(map.update({},p,{}).size(),1u);
    p.frame_id=2;
    EXPECT_TRUE(map.update({},p,{}).empty());
    map.update(pts,p,{});
    p.reset_map=true;
    EXPECT_TRUE(map.update({},p,{}).empty());
}

TEST(FreeView, ObjectMemoryMovesWithBoxAndDisappearsOnLoss) {
    GaussianMap map({});
    core::EgoPosePacket p; p.valid=true;
    core::Detection box{}; box.track_id=4; box.w=4; box.h=box.l=2;
    map.update({{1,0,0,.1f,1,2,3}},p,{box});
    box.x=10; box.rt=CV_PI/2; p.frame_id++;
    auto points=map.update({},p,{box});
    ASSERT_EQ(points.size(),1u);
    EXPECT_NEAR(points[0].x,10,1e-5);
    EXPECT_NEAR(points[0].y,1,1e-5);
    p.frame_id++;
    EXPECT_TRUE(map.update({},p,{}).empty());
    p.frame_id++;
    EXPECT_TRUE(map.update({},p,{box}).empty());
}

TEST(FreeView, RefinedTrackHandlesHeadingFlipsAndRejectsStaleGeometry) {
    MapOptions opt;
    opt.refine_tracks=true;
    GaussianMap map(opt);
    core::EgoPosePacket pose;
    pose.valid=true;
    core::Detection box{};
    box.track_id=1; box.w=4; box.l=box.h=2;
    map.update({{1.01f,.1f,0,.1f,50,0,0}},pose,{box});
    box.x=3; box.rt=CV_PI;
    ++pose.frame_id;
    auto a=map.update({},pose,{box});
    ASSERT_EQ(a.size(),1u);
    EXPECT_NEAR(a[0].x,4.01f,.001f);
    EXPECT_LT(a[0].opacity,255);
    EXPECT_LT(a[0].radius,.1f);
    ++pose.frame_id;
    box.w=8;
    EXPECT_TRUE(map.update({},pose,{box}).empty());
    ++pose.frame_id;
    map.update({{4,0,0,.1f,10,20,30}},pose,{box});
    ++pose.frame_id;
    map.update({},pose,{});
    ++pose.frame_id;
    EXPECT_TRUE(map.update({},pose,{box}).empty());
}

TEST(FreeView, RefinedTrackBlendsOnlyCompatibleObservations) {
    MapOptions opt;
    opt.refine_tracks=true;
    GaussianMap map(opt);
    core::EgoPosePacket pose;
    pose.valid=true;
    core::Detection box{};
    box.track_id=1; box.w=4; box.l=box.h=2;
    map.update({{1.01f,0,0,.1f,30,0,0}},pose,{box});
    ++pose.frame_id;
    auto a=map.update({{1.03f,0,0,.1f,60,0,0}},pose,{box});
    ASSERT_EQ(a.size(),1u);
    EXPECT_NEAR(a[0].x,1.023f,.001f);
    EXPECT_EQ(a[0].r,50);
    ++pose.frame_id;
    EXPECT_EQ(map.update({{1.01f,0,0,.1f,250,0,0}},pose,{box}).at(0).r,250);
}

TEST(FreeView, LocalPlaneKeepsForegroundAndSeparatesTrackSupport) {
    core::CameraColorObservation cam;
    cam.width=cam.height=96;
    cam.projection={48,120,0,0, 48,0,-120,0, 1,0,0,0};
    std::vector<core::PointXYZI> cloud;
    for (int i=-2;i<=2;++i) for (int j=-2;j<=2;++j)
        cloud.push_back({10,i*.65f,j*.55f,1});
    cv::Mat1w depth(24,24,uint16_t(1040));
    depth(12,12)=500;
    auto stats=constrainSurfaces(depth,{cam},cloud,{},1.84f);
    EXPECT_GT(stats.wall,0u);
    EXPECT_EQ(stats.vehicle,0u);
    EXPECT_EQ(depth(12,12),500);
    EXPECT_LT(depth(13,13),1040);
    core::Detection box{};
    box.x=10; box.w=box.l=box.h=3;
    depth.setTo(1040);
    auto vehicle=constrainSurfaces(depth,{cam},cloud,{box},1.84f);
    EXPECT_GT(vehicle.vehicle,0u);
    EXPECT_EQ(vehicle.wall,0u);
    box.l=1;
    auto mixed=constrainSurfaces(depth,{cam},cloud,{box},1.84f);
    EXPECT_EQ(mixed.vehicle+mixed.wall,0u);
    EXPECT_TRUE(flipDiagonal(5,5,5,10));
    EXPECT_FALSE(flipDiagonal(5,5,10,5));
    EXPECT_TRUE(stretched(1,30,2,12));
}

Scene example() {
    Scene scene;
    scene.points=std::make_shared<Points>(Points{{3,0,0,.5f,0,0,255},{0,0,0,.5f,255,0,0}});
    return scene;
}

Camera exampleCamera() {
    return Camera({{"render3d_width",101},{"render3d_height",101},{"view3d_target",{0,0,0}},
                   {"view3d_elevation",0},{"view3d_distance",5}});
}

TEST(FreeView, OrientedFootprintRespectsSurfaceAndPerspective) {
    MeshView v{};
    v.width=961; v.height=541; v.focal=500; v.far_plane=50;
    v.axes[0]=v.axes[4]=v.axes[8]=1;
    Splat point{0,0,10,.1f,10,20,30};
    Projected p{};
    ASSERT_TRUE(projectSplat(point,v,true,p));
    EXPECT_FLOAT_EQ(p.xx,p.yy);
    EXPECT_EQ(p.xy,0);
    point.ny=127;
    ASSERT_TRUE(projectSplat(point,v,true,p));
    EXPECT_GT(gaussianDistance(p,0,3),6.25f);
    EXPECT_LT(gaussianDistance(p,3,0),6.25f);
    const float base=p.yy;
    EXPECT_FLOAT_EQ(p.cutoff,6.25f);
    point.normal_scale=.12f;
    point.opacity=100;
    ASSERT_TRUE(projectSplat(point,v,true,p));
    EXPECT_GT(p.yy,base);
    EXPECT_LT(p.cutoff,6.25f);
    point.opacity=1;
    EXPECT_FALSE(projectSplat(point,v,true,p));
    point.opacity=255;
    point.nx=90; point.ny=90;
    ASSERT_TRUE(projectSplat(point,v,true,p));
    EXPECT_LT(gaussianDistance(p,2,2),gaussianDistance(p,2,-2));
    point.x=4; point.y=2;
    ASSERT_TRUE(projectSplat(point,v,true,p));
    EXPECT_GT(p.xx*p.yy-p.xy*p.xy,0);
    point.z=-10;
    EXPECT_FALSE(projectSplat(point,v,true,p));
}

TEST(FreeView, OrientedCudaMatchesCpu) {
    if (!cudaAvailable()) GTEST_SKIP() << "no CUDA device";
    auto scene=example();
    auto camera=exampleCamera();
    scene.points=std::make_shared<Points>(Points{{0,0,0,.45f,120,160,200,0,90,90},
        {0,.8f,0,.3f,80,130,30,0,127,0,125,.14f}});
    const auto cpu=scene.render(camera,false);
    EXPECT_LE(cv::norm(cpu,scene.render(camera,true),cv::NORM_INF),1);
}

TEST(FreeView, GaussianDepthAndColor) {
    const auto scene=example();
    auto camera=exampleCamera();
    EXPECT_EQ(scene.render(camera,false).at<cv::Vec3b>(50,50),cv::Vec3b(0,0,255));
    camera.azimuth=0;
    EXPECT_EQ(scene.render(camera,false).at<cv::Vec3b>(50,50),cv::Vec3b(255,0,0));
}

core::CameraColorObservation pinhole(const cv::Mat3b& rgb) {
    core::CameraColorObservation cam;
    cam.width=rgb.cols; cam.height=rgb.rows; cam.rgb=rgb.data;
    cam.projection={16,-16,0,0, 16,0,-16,0, 1,0,0,0};
    return cam;
}


TEST(FreeView, DepthGuidesUseLiveReturnsButRejectStaleOrUnobservedHistory) {
    cv::Mat3b rgb(32,32,cv::Vec3b(32,52,16));
    const auto cam=pinhole(rgb);
    const auto pose=core::identityTransform();
    const core::PointXYZI lidar{5,.78125f,2.03125f,0};  // grid (3,2)
    cv::Mat1w depth(8,8,ushort(540));
    const auto measured=buildSurfaces({cam},{lidar},pose,depth,1.84f,true,32);
    EXPECT_EQ(measured.depth_stats.live,1u);
    EXPECT_LT(measured.grids[0][19].camera_z,5.15f);
    EXPECT_GT(measured.grids[0][19].camera_z,5.f);
    EXPECT_FLOAT_EQ(measured.grids[0][0].camera_z,5.4f);
    const auto stale=buildSurfaces({cam},{},pose,depth,1.84f,true,32,{lidar});
    EXPECT_EQ(stale.depth_stats.temporal,0u);
    depth(2,3)=510;
    const auto recent=buildSurfaces({cam},{},pose,depth,1.84f,true,32,{lidar});
    EXPECT_EQ(recent.depth_stats.temporal,1u);
    EXPECT_LT(recent.grids[0][19].camera_z,5.1f);
    depth(2,3)=0;
    const auto missing=buildSurfaces({cam},{},pose,depth,1.84f,true,32,{lidar});
    EXPECT_EQ(missing.grids[0][19].camera_z,0.f);
    const auto restored=buildSurfaces({cam},{lidar},pose,depth,1.84f,true,32);
    EXPECT_EQ(restored.depth_stats.filled,1u);
    EXPECT_FLOAT_EQ(restored.grids[0][19].camera_z,5.f);
}

TEST(FreeView, DepthCompletionDoesNotBridgeColourOrDepthEdges) {
    cv::Mat3b rgb(32,32,cv::Vec3b(32,52,16));
    const auto cam=pinhole(rgb);
    cv::Mat1w depth(8,8,ushort(500));
    depth(2,3)=0;
    std::vector<core::PointXYZI> hits{{5,2.03125f,2.03125f,0},{5,-.46875f,2.03125f,0}};
    auto fill=[&] { return buildSurfaces({cam},hits,core::identityTransform(),depth,1.84f,true,32); };
    EXPECT_FLOAT_EQ(fill().grids[0][19].camera_z,5.f);
    hits.back()={10,-.9375f,4.0625f,0};
    EXPECT_EQ(fill().grids[0][19].camera_z,0.f);
    hits.back()={5,-.46875f,2.03125f,0};
    rgb(cv::Rect(12,8,4,4)).setTo(cv::Scalar::all(240));
    EXPECT_EQ(fill().grids[0][19].camera_z,0.f);
}

TEST(FreeView, OverlapUsesCameraBaselineAndRejectsOccludingSurface) {
    cv::Mat3b rgb(32,32,cv::Vec3b(32,52,16));
    const auto a=pinhole(rgb);
    auto b=a;
    b.projection[3]=-16; b.projection[7]=-16; b.projection[11]=-1;
    cv::Mat1w depth(16,8,ushort(500));
    auto fuse=[&] {return buildSurfaces({a,b},{},core::identityTransform(),depth,1.84f,true,32);};
    depth.rowRange(8,16).setTo(410);
    const auto valid=fuse();
    EXPECT_GT(valid.depth_stats.cross_view,0u);
    EXPECT_GT(valid.grids[0][19].camera_z,5.f);
    EXPECT_LT(valid.grids[0][19].camera_z,5.1f);
    depth.rowRange(8,16).setTo(250);
    const auto occluded=fuse();
    EXPECT_GT(occluded.depth_stats.rejected,0u);
    EXPECT_EQ(occluded.depth_stats.cross_view,0u);
    EXPECT_FLOAT_EQ(occluded.grids[0][19].camera_z,5.f);
}

TEST(FreeView, OnlineDepthAlignsMetricZAndKeepsCameraOrder) {
    cv::Mat3b rgb(120,160,cv::Vec3b(232,65,19));
    auto camera=pinhole(rgb);
    camera.projection={100,0,0,0, 0,100,0,0, 0,0,1,0};
    cv::Mat1f disparity(rgb.size());
    for (int y=0;y<rgb.rows;++y)
        for (int x=0;x<rgb.cols;++x) disparity(y,x)=1.f+.01f*x;
    std::vector<core::PointXYZI> cloud;
    for (int v=5;v<120;v+=20) for (int u=5;u<160;u+=10) {
        const float z=1.f/(.1f+.00025f*u);
        cloud.push_back({u*z/100,v*z/100,z,1});
        cloud.push_back({u*z/50,v*z/50,2*z,1}); // occluded return
    }
    cv::Mat1f predictions;
    cv::vconcat(cv::Mat1f(rgb.size(),1.f),disparity,predictions);
    const auto result=alignDepth({camera,camera},cloud,predictions,.08f,1.84f);
    EXPECT_EQ(result.fitted,1);
    ASSERT_EQ(result.surface_cm.size(),cv::Size(40,60));
    EXPECT_EQ(cv::countNonZero(result.surface_cm.rowRange(0,30)),0);
    EXPECT_NEAR(result.surface_cm(45,20),100/(.1+.00025*82),4);
    ASSERT_FALSE(result.supplement.empty());
    for (const auto& p:result.supplement) {
        EXPECT_NEAR(1/p.z,.1f+.00025f*100*p.x/p.z,.001f);
        EXPECT_EQ(p.r,232);
        EXPECT_EQ(p.b,19);
        EXPECT_FLOAT_EQ(p.radius,.08f);
    }
    disparity(0,0)=std::numeric_limits<float>::quiet_NaN();
    EXPECT_EQ(alignDepth({camera},cloud,disparity,.08f,1.84f).fitted,0);
    EXPECT_TRUE(alignDepth({camera},{},predictions,.08f,1.84f).supplement.empty());
}

TEST(FreeView, OccupancyAnchorsRejectOccludedAndInteriorCells) {
    core::OccupancyPacket grid;
    grid.width=8; grid.height=3; grid.depth=3;
    grid.origin_x=grid.origin_y=grid.origin_z=-1.5f;
    grid.voxel_size=1;
    grid.classes.resize(grid.cellCount());
    EXPECT_TRUE(occupancyAnchors(grid,1.84f).empty());
    for (int i:{3,4,6}) grid.classes[grid.cellIndex(i,1,1)]=1;
    const auto anchors=occupancyAnchors(grid,1.84f);
    ASSERT_EQ(anchors.size(),1u);
    EXPECT_FLOAT_EQ(anchors.front().x,2);
    grid.classes.pop_back();
    EXPECT_THROW(occupancyAnchors(grid,1.84f),std::invalid_argument);
}

TEST(FreeView, OnlyVisionAllowsSupportedScaleOnlyFit) {
    cv::Mat3b rgb(120,160,cv::Vec3b(232,65,19));
    auto camera=pinhole(rgb);
    camera.projection={80,-100,0,0, 60,0,-700,0, 1,0,0,0};
    cv::Mat1f disparity(rgb.size());
    for (int y=0;y<rgb.rows;++y)
        for (int x=0;x<rgb.cols;++x) disparity(y,x)=1.f+.001f*x;
    std::vector<core::PointXYZI> anchors;
    for (int v=5;v<120;v+=10) for (int u=5;u<160;u+=10) {
        const float z=10.f+.01f*u;
        anchors.push_back({z,(80-u)*z/100,(60-v)*z/700,0});
    }
    EXPECT_EQ(alignDepth({camera},anchors,disparity,.08f,1.84f).fitted,0);
    const auto result=alignDepth({camera},anchors,disparity,.08f,1.84f,true);
    EXPECT_EQ(result.fitted,1);
    EXPECT_EQ(result.scale_only,1);
}

TEST(FreeView, RejectsMixedDepthSources) {
    for (const char* key:{"depth_dir","surface_dir"})
        EXPECT_THROW(core::NodeFactory::instance().create("gaussian_map",
                     {{"depth_engine","model.plan"},{key,"cached"}}),std::invalid_argument);
}

TEST(FreeView, SurfaceUnprojectionAndFallback) {
    cv::Mat3b rgb(32,32,cv::Vec3b(224,57,5));
    const auto cam=pinhole(rgb);
    core::EgoPosePacket pose;
    pose.transform[3]=7;
    auto surfaces=buildSurfaces({cam},{},pose.transform,cv::Mat1w(8,8,ushort(500)),1.84f);
    ASSERT_EQ(surfaces.grids.size(),1u);
    const auto& sample=surfaces.grids[0][2*8+3];
    EXPECT_NEAR(sample.world[0],12,1.e-5);
    EXPECT_NEAR(sample.world[1],.78125,1.e-5);
    EXPECT_NEAR(sample.world[2],2.03125,1.e-5);
    EXPECT_EQ(sample.bgr,cv::Vec3b(5,57,224));
    auto fallback=buildSurfaces({cam},{},pose.transform,cv::Mat1b(8,8,uchar(8)),1.84f);
    ASSERT_EQ(fallback.grids.size(),1u);
    EXPECT_NEAR(fallback.grids[0].back().world[2],-1.84,1.e-4);
    auto bad=cam;
    bad.projection={};
    EXPECT_TRUE(buildSurfaces({bad},{},pose.transform,{},1.84f).grids.empty());
}

TEST(FreeView, DepthHistoryReprojectsAndRejectsOcclusionsTracksAndResets) {
    DepthHistory history;
    core::CameraColorObservation camera;
    camera.width=camera.height=32;
    camera.projection={16,0,0,0, 16,0,0,0, 1,0,0,0};
    core::EgoPosePacket pose;
    core::PointCloudPacket cloud;
    cv::Mat1w depth(8,8,uint16_t(1030));
    depth(4,5)=600;
    depth(4,3)=0;
    auto update=[&](std::vector<core::Detection> tracks={}) {
        ++cloud.frame_id;
        cloud.timestamp_ns+=500000000;
        return history.refine(depth,{camera},cloud,pose,tracks,1.84f);
    };
    cloud.points={{11,0,0,1}};
    EXPECT_EQ(update(),0u);
    cloud.points.clear();
    pose.transform[3]=1;
    EXPECT_GT(update(),0u);
    EXPECT_LT(depth(4,4),1030);
    EXPECT_GT(depth(4,4),1000);
    EXPECT_EQ(depth(4,5),600);
    EXPECT_EQ(depth(4,3),0);
    cloud.points={{10,0,0,1}};
    core::Detection box{};
    box.x=10;
    box.h=box.l=box.w=2;
    EXPECT_EQ(update({box}),0u);
    EXPECT_EQ(update(),0u);
    EXPECT_EQ(update({box}),0u);
    EXPECT_EQ(update(),0u);
    pose.reset_map=true;
    EXPECT_EQ(update(),0u);
    pose.reset_map=false;
    ++cloud.frame_id;
    EXPECT_EQ(update(),0u);
}

TEST(FreeView, LoadsAndProjectsGlobalNavigationOverlay) {
    const std::filesystem::path directory =
        std::filesystem::temp_directory_path() / "lidar-navigation-overlay-test";
    std::filesystem::create_directories(directory);
    const auto route = directory / "route.csv";
    const auto trajectory = directory / "trajectory.csv";
    const auto summary = directory / "summary.json";
    {
        std::ofstream out(route);
        out << "index,x,y,z,clearance_m,heading_rad,arc_length_m\n"
            << "0,0,0,0,1.5,0,0\n"
            << "1,10,0,0,1.5,0,10\n";
    }
    {
        std::ofstream out(trajectory);
        out << "step,time_s,x,y,yaw_rad,speed_mps,steering_rad,throttle,brake,"
               "route_s,cross_track_m,remaining_m,route_segment,"
               "target_forward_m,target_left_m\n"
            << "0,0,0,0,0,0,0,0,0,0,0,10,0,3,0\n"
            << "1,1,5,.2,0,3,.1,1,0,5,.2,5,0,2,1\n"
            << "2,2,10,0,0,0,0,0,1,10,0,0,0,0,0\n";
    }
    {
        std::ofstream out(summary);
        out << R"({"recording_duration_s":1.8,"vehicle":{"length_m":4.2,"width_m":1.8}})";
    }
    const auto navigation = NavigationOverlay::load(
        route.string(), trajectory.string(), summary.string());
    EXPECT_FLOAT_EQ(navigation->length(), 10);
    EXPECT_FLOAT_EQ(navigation->duration(), 2);
    EXPECT_DOUBLE_EQ(navigation->recording_duration(), 1.8);
    EXPECT_FLOAT_EQ(navigation->vehicle_length(), 4.2f);
    EXPECT_FLOAT_EQ(navigation->vehicle_width(), 1.8f);
    EXPECT_NEAR(navigation->progress_at(2.5f, .4f), 2.5f, 1e-5f);
    const auto pose = navigation->pose_at_progress(5.0f);
    EXPECT_NEAR(pose.x, 5.0f, 1e-5f);
    EXPECT_NEAR(pose.y, .2f, 1e-5f);
    EXPECT_NEAR(pose.speed, 3.0f, 1e-5f);
    EXPECT_NEAR(pose.cross_track, .2f, 1e-5f);
    const auto timed = navigation->pose_at_time(.5f);
    EXPECT_NEAR(timed.x, 2.5f, 1e-5f);
    EXPECT_NEAR(timed.y, .1f, 1e-5f);
    EXPECT_NEAR(timed.route_s, 2.5f, 1e-5f);
    EXPECT_NEAR(timed.speed, 1.5f, 1e-5f);
    EXPECT_NEAR(timed.steering, .05f, 1e-5f);
    EXPECT_NEAR(timed.cross_track, .1f, 1e-5f);
    EXPECT_NEAR(navigation->pose_at_time(-1).x, 0.0f, 1e-5f);
    EXPECT_NEAR(navigation->pose_at_time(99).x, 10.0f, 1e-5f);
    EXPECT_EQ(navigation->local_at_time(.5f), nullptr);

    Render3DConfig view;
    view.width = 320;
    view.height = 180;
    view.fov_deg = 60;
    view.max_distance = 80;
    view.view_pos = {-5, 0, 5};
    view.view_target = {5, 0, 0};
    core::TemporalOccupancyPacket ego;
    ego.ego_x = 2;
    ego.ego_y = 0;
    ego.ego_z = 1.84f;
    cv::Mat image(180, 320, CV_8UC3, cv::Scalar(0, 0, 0));
    cv::Mat1f depth;
    paintNavigationOverlay(*navigation, ego, view, depth, image);
    EXPECT_GT(cv::countNonZero(image.reshape(1)), 1000);
    EXPECT_EQ(navigation->local_at_progress(2), nullptr);
    const auto timed_plans = directory / "timed_local_plans.csv";
    {
        std::ofstream local(timed_plans);
        local << "step,time_ahead_s,x,y\n"
              << "0,1,5,.2\n"
              << "0,2,8,.1\n"
              << "1,1,10,0\n";
    }
    const auto timed_guided = NavigationOverlay::load(
        route.string(), trajectory.string(), summary.string(), timed_plans.string());
    ASSERT_NE(timed_guided->local_at_time(.5f), nullptr);
    EXPECT_EQ(timed_guided->local_at_time(.5f)->points.size(), 3u);
    EXPECT_FLOAT_EQ(timed_guided->local_at_time(.5f)->horizon_s, 2);
    EXPECT_NEAR(timed_guided->local_at_time(.5f)->target[0], 3, 1e-5);
    EXPECT_NEAR(timed_guided->local_at_time(.5f)->target[1], 0, 1e-5);
    ASSERT_NE(timed_guided->local_at_time(1.5f), nullptr);
    EXPECT_EQ(timed_guided->local_at_time(1.5f)->points.size(), 2u);
    EXPECT_FLOAT_EQ(timed_guided->local_at_time(1.5f)->horizon_s, 1);
    EXPECT_NEAR(timed_guided->local_at_time(1.5f)->target[0], 7, 1e-5);
    EXPECT_NEAR(timed_guided->local_at_time(1.5f)->target[1], 1.2, 1e-5);
    EXPECT_EQ(timed_guided->local_at_time(2), nullptr);
    cv::Mat timed_image = cv::Mat::zeros(image.size(), image.type());
    paintNavigationOverlay(*timed_guided, ego, view, depth, timed_image, .5f);
    EXPECT_GT(cv::countNonZero(timed_image.reshape(1)), 1000);

    const auto bad_time = directory / "bad_time.csv";
    {
        std::ofstream out(bad_time);
        out << "step,time_s,x,y,yaw_rad,speed_mps,steering_rad,throttle,brake,"
               "route_s,cross_track_m,remaining_m,route_segment,"
               "target_forward_m,target_left_m\n"
            << "0,0,0,0,0,0,0,0,0,0,0,10,0,0,0\n"
            << "1,1,5,0,0,0,0,0,0,5,0,5,0,0,0\n"
            << "2,1,10,0,0,0,0,0,0,10,0,0,0,0,0\n";
    }
    EXPECT_THROW(NavigationOverlay::load(route.string(), bad_time.string()),
                 std::runtime_error);
    const auto bad_summary = directory / "bad_summary.json";
    std::ofstream(bad_summary) << R"({"recording_duration_s":-1})";
    EXPECT_THROW(NavigationOverlay::load(
                     route.string(), trajectory.string(), bad_summary.string()),
                 std::runtime_error);

    const auto plans = directory / "local_plans.csv";
    {
        std::ofstream out(trajectory);
        out << "step,x,y,yaw_rad,speed_mps,steering_rad,route_s,cross_track_m,"
               "target_forward_m,target_left_m\n"
            << "0,0,0,0,0,0,0,0,3,0\n"
            << "1,5,.2,1.570796,3,.1,5,.2,2,1\n"
            << "2,10,0,0,0,0,10,0,0,0\n";
        std::ofstream local(plans);
        local << "step,time_ahead_s,x,y\n0,1,5,.2\n0,2,8,.1\n1,1,10,0\n";
    }
    auto guided = NavigationOverlay::load(route.string(), trajectory.string(), "", plans.string());
    const auto* first = guided->local_at_progress(4.9f);
    ASSERT_NE(first, nullptr);
    EXPECT_EQ(first->points.size(), 3u);
    EXPECT_FLOAT_EQ(first->horizon_s, 2);
    const auto* second = guided->local_at_progress(5);
    ASSERT_NE(second, nullptr);
    EXPECT_NEAR(second->target[0], 4, 1e-5);
    EXPECT_NEAR(second->target[1], 2.2, 1e-5);
    EXPECT_EQ(guided->local_at_progress(10), nullptr);
    cv::Mat guided_image = cv::Mat::zeros(image.size(), image.type());
    paintNavigationOverlay(*guided, ego, view, depth, guided_image);
    cv::Mat green;
    cv::inRange(guided_image, cv::Scalar(85, 235, 85), cv::Scalar(100, 255, 105), green);
    EXPECT_GT(cv::countNonZero(green), 0);
    std::ofstream(plans) << "step,time_ahead_s,x,y\n0,1,9,.2\n1,1,10,0\n";
    EXPECT_THROW(NavigationOverlay::load(route.string(), trajectory.string(), "", plans.string()),
                 std::runtime_error);
    std::filesystem::remove_all(directory);
}

TEST(FreeView, RoadHistoryReprojectsAndExpires) {
    cv::Mat3b rgb(32,32,cv::Vec3b(20,80,160));
    const auto cam=pinhole(rgb);
    core::EgoPosePacket pose;
    RoadMemory road;
    auto grid=buildSurfaces({cam},{},pose.transform,{},1.84f);
    road.update(grid,pose.transform,{cam},0,2);
    cv::Mat1b valid;
    cv::extractChannel(grid.road,valid,3);
    ASSERT_GT(cv::countNonZero(valid),0);
    const auto first=cv::moments(valid);
    for (auto& p:grid.grids[0]) p.camera_z=0;
    pose.transform[3]=.6f;
    road.update(grid,pose.transform,{cam},1,2);
    cv::extractChannel(grid.road,valid,3);
    auto moved=cv::moments(valid);
    ASSERT_GT(moved.m00,0);
    EXPECT_NEAR(first.m10/first.m00-moved.m10/moved.m00,20,1);
    road.update(grid,pose.transform,{cam},2,2);
    cv::extractChannel(grid.road,valid,3);
    EXPECT_EQ(cv::countNonZero(valid),0);
}

TEST(FreeView, BackgroundOnlyUsesOneContinuousUntrackedFrame) {
    BackgroundMemory history;
    CameraSurfaces s;
    s.width=s.height=3;
    s.grids.emplace_back(9,SurfaceVertex{{8,0,0},8,{15,35,85}});
    core::EgoPosePacket pose;
    pose.valid=true;
    auto step=[&](std::vector<core::Detection> tracks={}) {
        ++pose.frame_id;
        pose.timestamp_ns+=500000000;
        history.update(s,pose,tracks);
        return s.background.size();
    };
    EXPECT_EQ(step(),0u);
    EXPECT_EQ(step(),1u);
    pose.transform[3]=2;
    core::Detection box{};
    box.x=6;
    box.w=box.l=box.h=1;
    EXPECT_EQ(step({box}),0u);
    EXPECT_EQ(step(),0u);
    EXPECT_EQ(step(),1u);
    ++pose.frame_id;
    EXPECT_EQ(step(),0u);
    pose.reset_map=true;
    EXPECT_EQ(step(),0u);
    pose.reset_map=false;
    pose.timestamp_ns+=500000000;
    EXPECT_EQ(step(),0u);
    s.grids[0][3].camera_z=2;
    EXPECT_EQ(step(),1u);
    EXPECT_EQ(step(),0u);
}

TEST(FreeView, DisocclusionFavoursBackgroundWithoutWritingDepth) {
    auto camera=exampleCamera();
    core::TemporalOccupancyPacket pose;
    const auto view=camera.world(pose);
    CameraSurfaces s;
    s.grids.emplace_back();
    cv::Mat3b image(101,101,cv::Vec3b::all(0));
    cv::Mat1f depth(101,101,1.e30f);
    image.colRange(0,40).setTo(cv::Scalar(0,0,200));
    depth.colRange(0,40).setTo(4);
    image.colRange(61,101).setTo(cv::Scalar(200,0,0));
    depth.colRange(61,101).setTo(16);
    const auto original=depth.clone();
    const cv::Mat1b mask(101,101,uchar(0));
    composite(view,pose,&s,false,mask,image,depth,nullptr,Layers::Off);
    EXPECT_GT(image(50,50)[0],175);
    EXPECT_LT(image(50,50)[2],25);
    EXPECT_EQ(image(50,10),cv::Vec3b(0,0,200));
    EXPECT_EQ(image(50,90),cv::Vec3b(200,0,0));
    EXPECT_EQ(cv::norm(depth,original,cv::NORM_INF),0);
    auto history = std::make_shared<core::TextureKeyframe>();
    history->eye = {-5,0,0};
    history->center = {8,0,0};
    history->quality = 1;
    history->samples = {{8,0,0,0,255,0,255}, {12,0,0,255,0,0,255}};
    auto reverse = std::make_shared<core::TextureKeyframe>(*history);
    reverse->eye = {18,0,0};
    reverse->samples = {{7,0,0,255,0,0,255}};
    core::TextureViews views{reverse,history};
    EXPECT_GT(textureScore(*history, {-5,0,0}), 0);
    EXPECT_GT(textureScore(*reverse, {16,0,0}), 0);
    EXPECT_EQ(textureScore(*reverse, {-5,0,0}), 0);
    composite(view,pose,&s,false,mask,image,depth,nullptr,Layers::Off,{views});
    EXPECT_GT(image(50,50)[1],100);
    EXPECT_EQ(image(50,10),cv::Vec3b(0,0,200));
    EXPECT_EQ(cv::norm(depth,original,cv::NORM_INF),0);
    s.background.push_back({{8,0,0},8,{0,255,0}});
    composite(view,pose,&s,false,mask,image,depth,nullptr,Layers::Off);
    EXPECT_GT(image(50,50)[1],100);
    EXPECT_EQ(cv::norm(depth,original,cv::NORM_INF),0);
}

TEST(FreeView, VehicleSamplesFollowTrackAndExpireOnLossResetOrTimeout) {
    VehicleTextureMemory memory;
    CameraSurfaces s;
    core::EgoPosePacket pose;
    pose.valid=true;
    core::Detection box{};
    box.track_id=42;
    box.w=4; box.l=box.h=2;
    const Points measured{{1,0,0,.1f,100,50,25},{1,0,-.95f,.1f,255,0,0}};
    auto step=[&](const Points& points) {
        ++pose.frame_id;
        pose.timestamp_ns+=100000000;
        s.setOccluders(pose.transform,{box});
        return memory.update(s,pose,points,3);
    };
    EXPECT_EQ(step(measured),0u);
    ASSERT_EQ(s.occluders.at(0).texture.size(),1u);
    box.x=2; box.rt=CV_PI;
    EXPECT_EQ(step({}),1u);
    auto saved=s.occluders[0].texture.at(0);
    EXPECT_NEAR(saved.world[0],3,.001);
    EXPECT_EQ(saved.bgr,cv::Vec3b(25,50,100));
    EXPECT_LT(saved.weight,1);
    EXPECT_EQ(step({}),1u);
    EXPECT_EQ(step({}),0u);
    step(measured);
    pose.timestamp_ns+=1000000000;
    EXPECT_EQ(step({}),0u);
    step(measured);
    pose.reset_map=true;
    EXPECT_EQ(step({}),0u);
    pose.reset_map=false;
    step(measured);
    box.track_id=7;
    EXPECT_EQ(step({}),0u);
    box.track_id=42;
    EXPECT_EQ(step({}),0u);
    step(measured);
    box.class_id=1;
    EXPECT_EQ(step({}),0u);
}

TEST(FreeView, VehicleTextureFillsOnlyItsOwnVisibleHoles) {
    auto camera=exampleCamera();
    core::TemporalOccupancyPacket pose;
    const auto view=camera.world(pose);
    CameraSurfaces s;
    s.grids.emplace_back();
    core::Detection near{};
    near.track_id=4;
    near.w=near.l=near.h=2;
    auto far=near;
    far.x=3; far.track_id=9;
    s.setOccluders(core::identityTransform(),{far,near});
    s.occluders[0].texture.push_back({{2,0,0},{0,0,255},1});
    cv::Mat1b mask(101,101,uchar(0));
    cv::Mat1f depth(101,101,1.e30f);
    depth.col(0).setTo(12);
    depth(50,51)=3;
    const auto original=depth.clone();
    cv::Mat3b image(101,101,cv::Vec3b::all(0));
    composite(view,pose,&s,false,mask,image,depth,nullptr,Layers::Off);
    EXPECT_EQ(image(50,50),cv::Vec3b::all(0));
    for (int i=-2; i<=2; ++i)
        s.occluders[1].texture.push_back({{-1,i*.05f,0},{0,255,0},1});
    composite(view,pose,&s,false,mask,image,depth,nullptr,Layers::Off);
    EXPECT_GT(image(50,50)[1],100);
    EXPECT_EQ(image(50,50)[2],0);
    EXPECT_EQ(image(50,51),cv::Vec3b::all(0));
    EXPECT_EQ(cv::norm(depth,original,cv::NORM_INF),0);
}

TEST(FreeView, TrackOcclusionRejectsOnlyHiddenMapAndHistory) {
    auto camera=exampleCamera();
    core::TemporalOccupancyPacket pose;
    const auto view=camera.world(pose);
    CameraSurfaces surfaces;
    surfaces.grids.emplace_back();
    core::Detection box{};
    box.track_id=7;
    box.x=10;
    box.w=box.l=box.h=2;
    auto transform=core::identityTransform();
    transform[3]=-10;
    surfaces.setOccluders(transform,{box});
    ASSERT_EQ(surfaces.occluders.size(),1u);
    auto history=std::make_shared<core::TextureKeyframe>();
    history->eye={-5,0,0};
    history->center={8,0,0};
    history->quality=1;
    history->samples={{8,0,0,0,255,0,255}};
    surfaces.background.push_back({{8,0,0},8,{0,255,0}});
    cv::Mat1b mask(101,101,uchar(255));
    cv::Mat1f depth(101,101,10.f);
    cv::Mat3b image(101,101,cv::Vec3b(150,0,0));
    // Dense map geometry behind a live track must not win by pixel coverage.
    composite(view,pose,&surfaces,false,mask,image,depth,nullptr,Layers::Off,{{history}});
    EXPECT_GT(depth(50,50),1.e20f);
    EXPECT_EQ(image(50,50)[1],0);
    EXPECT_FLOAT_EQ(depth(3,3),10);
    // Preserve a closer foreground surface and current camera observations.
    depth.setTo(3);
    mask(50,50)=0;
    depth(50,50)=10;
    composite(view,pose,&surfaces,false,mask,image,depth,nullptr,Layers::Off);
    EXPECT_FLOAT_EQ(depth(50,50),10);
    EXPECT_FLOAT_EQ(depth(50,53),3);
    surfaces.setOccluders(transform,{});
    EXPECT_TRUE(surfaces.occluders.empty());
}

TEST(FreeView, NarrowVerticalSurfaceRequiresOpposingSupport) {
    auto camera=exampleCamera();
    core::TemporalOccupancyPacket pose;
    CameraSurfaces s;
    s.version=41; s.grids.emplace_back();
    cv::Mat1b mask(101,101,uchar(255));
    cv::Mat1f depth(101,101,20.f);
    cv::Mat3b image(101,101,cv::Vec3b::all(120));
    depth.col(50).setTo(6);
    depth(cv::Rect(26,26,5,5)).setTo(6);
    composite(camera.world(pose),pose,&s,false,mask,image,depth,nullptr,Layers::Off);
    EXPECT_FLOAT_EQ(depth(50,50),6);
    EXPECT_GT(depth(28,28),1.e20f);
}

TEST(FreeView, PartlyVisibleTrackStillBlocksTheBackground) {
    auto camera=exampleCamera();
    core::TemporalOccupancyPacket pose;
    CameraSurfaces s;
    s.version=41; s.grids.emplace_back();
    core::Detection box{};
    box.track_id=3; box.w=box.l=box.h=2; box.x=-4.2f;
    s.setOccluders(core::identityTransform(),{box});
    cv::Mat1b mask(101,101,uchar(255));
    cv::Mat1f depth(101,101,20.f);
    cv::Mat3b image(101,101,cv::Vec3b::all(80));
    composite(camera.world(pose),pose,&s,false,mask,image,depth,nullptr,Layers::Off);
    EXPECT_GT(depth(50,50),1.e20f);
    box.x=-8;
    s.setOccluders(core::identityTransform(),{box});
    depth.setTo(20);
    composite(camera.world(pose),pose,&s,false,mask,image,depth,nullptr,Layers::Off);
    EXPECT_FLOAT_EQ(depth(50,50),20.f);
}

TEST(FreeView, GuardedHistoryRejectsNewVisibilityAndStrongColourChanges) {
    TemporalResolve history;
    MeshView view{8,8,8,100,{}, {1,0,0,0,1,0,0,0,1},{}};
    cv::Mat img(8,8,CV_8UC3,cv::Scalar::all(120));
    cv::Mat1f depth(8,8,5.f);
    depth(2,2)=3;
    history.resolve(view,img,depth,{},0,0,true);
    img.setTo(cv::Scalar::all(100));
    img.at<cv::Vec3b>(5,5)=cv::Vec3b::all(10);
    depth.setTo(5);
    history.resolve(view,img,depth,{},1,0,true);
    EXPECT_EQ(img.at<cv::Vec3b>(2,2)[0],100);
    EXPECT_EQ(img.at<cv::Vec3b>(5,5)[0],10);
    EXPECT_GT(img.at<cv::Vec3b>(4,4)[0],img.at<cv::Vec3b>(2,3)[0]);
}

TEST(FreeView, MixedDepthSplatsAreNotASupportedSurface) {
    auto camera=exampleCamera();
    core::TemporalOccupancyPacket pose;
    CameraSurfaces surfaces;
    surfaces.grids.emplace_back();
    cv::Mat1b mask(101,101,uchar(255));
    cv::Mat1f depth(101,101,12.f);
    depth(cv::Rect(48,48,5,5)).setTo(4);
    cv::Mat3b image(101,101,cv::Vec3b(150,0,0));
    composite(camera.world(pose),pose,&surfaces,false,mask,image,depth,nullptr,Layers::Off);
    EXPECT_GT(depth(50,50),1.e20f);
    EXPECT_FLOAT_EQ(depth(50,55),12);
    depth.setTo(1.e30f);
    depth(50,50)=4;
    composite(camera.world(pose),pose,&surfaces,false,mask,image,depth,nullptr,Layers::Off);
    EXPECT_EQ(image(50,50),cv::Vec3b(16,12,12));
}

TEST(FreeView, TexturedVisibilityAndSupersampling) {
    auto cam=exampleCamera();
    cam.supersample=2;
    auto scene=example();
    auto surfaces=std::make_shared<CameraSurfaces>();
    surfaces->width=surfaces->height=2;
    surfaces->grids.push_back({{{-1,2,2},4,{12,165,91}},{{-1,-2,2},4,{12,165,91}},
                               {{-1,2,-2},4,{12,165,91}},{{-1,-2,-2},4,{12,165,91}}});
    scene.surfaces=surfaces;
    const auto image=scene.render(cam,false);
    EXPECT_EQ(image.size(),cv::Size(101,101));
    EXPECT_EQ(image.at<cv::Vec3b>(50,50),cv::Vec3b(12,165,91));
    // A single isolated return should be suppressed, a foreground surface
    // with consistent neighbours should occlude the distant texture.
    for (auto& p:surfaces->grids[0]) p.world[0]=6;
    EXPECT_EQ(scene.render(cam,false).at<cv::Vec3b>(50,50),cv::Vec3b(12,165,91));
    auto wall=std::make_shared<Points>();
    for (int i=-8;i<=8;++i) for (int j=-8;j<=8;++j)
        wall->push_back({0,.025f*i,.025f*j,.04f,255,0,0});
    scene.points=wall;
    EXPECT_EQ(scene.render(cam,false).at<cv::Vec3b>(50,50),cv::Vec3b(0,0,255));
    EXPECT_THROW(Camera(nlohmann::json{{"view3d_supersample",3}}),std::invalid_argument);
}

TEST(FreeView, TimelineInterpolatesShortestYawAndKeepsWorldGeometry) {
    using namespace std::chrono_literals;
    auto a=std::make_shared<Scene>(example());
    auto b=std::make_shared<Scene>(example());
    a->sample_time=RenderClock::now();
    b->sample_time=a->sample_time+100ms;
    a->dispatch_time=a->sample_time-75ms;
    b->dispatch_time=b->sample_time-65ms;
    b->pose.frame_id=1;
    a->pose.timestamp_ns=100000000;
    b->pose.timestamp_ns=220000000;
    a->pose.ego_yaw=179*CV_PI/180;
    b->pose.ego_yaw=-179*CV_PI/180;
    b->pose.ego_x=3;
    b->pose.ego_y=6;
    b->pose.ego_z=-3;
    History frames{a,b};
    bool between=false;
    auto first=sampleScene(frames,a->sample_time+33333334ns,between);
    EXPECT_TRUE(between);
    EXPECT_EQ(first.points,a->points);
    EXPECT_NEAR(first.motion_ns,40000000,10);
    EXPECT_EQ(first.pose.timestamp_ns,a->pose.timestamp_ns);
    EXPECT_EQ(first.dispatch_time,a->dispatch_time);
    EXPECT_NEAR(first.pose.ego_x,1,1.e-4);
    EXPECT_NEAR(first.pose.ego_y,2,1.e-4);
    EXPECT_NEAR(first.pose.ego_z,-1,1.e-4);
    EXPECT_NEAR(first.pose.ego_yaw,179.66667*CV_PI/180,1.e-5);
    auto second=sampleScene(frames,a->sample_time+66666668ns,between);
    EXPECT_EQ(second.points,b->points);
    EXPECT_NEAR(second.motion_ns,-40000000,10);
    EXPECT_EQ(second.pose.timestamp_ns,b->pose.timestamp_ns);
    EXPECT_EQ(second.dispatch_time,b->dispatch_time);
    EXPECT_NEAR(second.pose.ego_x,2,1.e-4);
    EXPECT_FLOAT_EQ(a->pose.ego_x,0);
    EXPECT_FLOAT_EQ(sampleScene(frames,b->sample_time+100ms,between).pose.ego_x,3);
    EXPECT_FALSE(between);
    EXPECT_EQ(sampleScene(frames,a->sample_time-1ms,between).points,a->points);
    b->reset_map=true;
    EXPECT_FLOAT_EQ(sampleScene(frames,a->sample_time+80ms,between).pose.ego_x,0);
    EXPECT_FALSE(between);
    b->reset_map=false;
    b->pose.frame_id=3;
    EXPECT_FLOAT_EQ(sampleScene(frames,a->sample_time+80ms,between).pose.ego_x,0);
    EXPECT_FALSE(between);
}

TEST(FreeView, CompactGridKeepsUpdatesAtCapacityAndReusesExpiredCells) {
    MapOptions opt;
    opt.max_points=3000;
    opt.history=2;
    opt.range=250;
    GaussianMap map(opt);
    core::EgoPosePacket pose;
    pose.valid=true;
    Points input;
    for (int i=0;i<=3000;++i) input.push_back({.061f*i,0,0,.1f,1,2,3});
    ASSERT_EQ(map.update(input,pose,{}).size(),3000u);
    pose.frame_id=1;
    Points refreshed;
    for (int i=1;i<3000;i+=2) {
        auto p=input[i]; p.r=200;
        refreshed.push_back(p);
    }
    map.update(refreshed,pose,{});
    pose.frame_id=2;
    const auto now=map.update({input.back()},pose,{});
    ASSERT_EQ(now.size(),1501u);
    EXPECT_EQ(std::count_if(now.begin(),now.end(),[](const auto& p){return p.r==200;}),1500);
    pose.frame_id=3;
    ASSERT_EQ(map.update({input.back()},pose,{}).size(),1u);
}

TEST(FreeView, PlanAndOccupancyMatchMapFrameAndTransform) {
    PerceptionHistory history;
    auto plan=std::make_shared<core::PlanningPacket>();
    plan->frame_id=4;
    plan->is_feasible=true;
    plan->trajectory.resize(2);
    plan->trajectory.back().x=6;
    auto occ=std::make_shared<core::OccupancyPacket>();
    occ->frame_id=4;
    occ->width=2; occ->height=3; occ->depth=2;
    occ->origin_z=-2; occ->voxel_size=.4f;
    occ->classes.resize(occ->cellCount());
    occ->classes[occ->cellIndex(0,0,0)]=9;
    occ->classes[occ->cellIndex(0,1,0)]=9;
    occ->classes[occ->cellIndex(0,1,1)]=1;
    occ->classes[occ->cellIndex(1,1,1)]=11;
    auto control=std::make_shared<core::ControlCommandPacket>();
    control->frame_id=4;
    control->command.is_valid=true;
    control->command.status="Tracking";
    control->command.throttle=.4f;
    ASSERT_TRUE(history.push(plan));
    ASSERT_TRUE(history.push(occ));
    ASSERT_TRUE(history.push(control));
    GaussianPacket frame;
    frame.frame_id=3;
    EXPECT_EQ(history.sample(frame)->state,PlanState::Missing);
    frame.frame_id=4;
    frame.world_from_lidar={0,-1,0,4, 1,0,0,5, 0,0,1,2, 0,0,0,1};
    const auto overlay=history.sample(frame);
    EXPECT_EQ(overlay->state,PlanState::Ready);
    ASSERT_EQ(overlay->path.size(),2u);
    EXPECT_FLOAT_EQ(overlay->path.back()[0],4.f);
    EXPECT_FLOAT_EQ(overlay->path.back()[1],11.f);
    EXPECT_NEAR(overlay->path.back()[2],.21f,.001f);
    EXPECT_FLOAT_EQ(overlay->length,6.f);
    ASSERT_EQ(overlay->labels.size(),cv::Size(3,2));
    EXPECT_EQ(overlay->labels(0,0),Perception::Road);
    EXPECT_EQ(overlay->labels(0,1),Perception::Obstacle);
    EXPECT_EQ(overlay->labels(1,1),Perception::Other);
    EXPECT_EQ(overlay->labels(1,2),Perception::Unknown);
    EXPECT_EQ(overlay->control.get(),control.get());
    frame.frame_id=plan->frame_id=5;
    plan->is_feasible=false;
    history.push(plan);
    const auto blocked=history.sample(frame);
    EXPECT_EQ(blocked->state,PlanState::Infeasible);
    EXPECT_TRUE(blocked->path.empty());
    EXPECT_TRUE(blocked->labels.empty());
    ++frame.frame_id;
    EXPECT_EQ(history.sample(frame)->state,PlanState::Missing);
}

TEST(FreeView, ControlStatusShowsEmergencyBrakeOverlay) {
    Camera cam({{"view3d_perception",true},{"render3d_width",640},
                {"render3d_height",240}});
    Scene scene;
    scene.points=std::make_shared<Points>();
    auto overlay=std::make_shared<Perception>();
    auto control=std::make_shared<core::ControlCommandPacket>();
    control->emergency=true;
    control->command.is_valid=false;
    control->command.brake=1.0f;
    control->command.status="EmergencyStop: Localization degraded";
    control->total_latency_ms=123.0;
    overlay->control=control;
    scene.perception=overlay;
    const auto image=scene.render(cam,false);
    cv::Mat red;
    cv::inRange(image,cv::Scalar(30,30,200),cv::Scalar(80,80,255),red);
    EXPECT_GT(cv::countNonZero(red),20);
}

TEST(FreeView, InstanceOverlayUsesOnlyMatchingSamplesAndRetainsStationaryBoxes) {
    PerceptionHistory history;
    GaussianPacket frame;
    auto send=[&](int id,float x,uint64_t time) {
        frame.frame_id=id;
        frame.timestamp_ns=(id+1)*500000000ULL;
        auto tracks=std::make_shared<core::DetectionPacket>();
        tracks->frame_id=id;
        tracks->timestamp_ns=time;
        auto& d=tracks->detections.emplace_back();
        d.x=x; d.w=4; d.l=2; d.h=1.6f; d.class_id=0;
        d.track_id=7; d.track_age=id+1; d.speed=2;
        EXPECT_TRUE(history.push(tracks));
        return history.sample(frame);
    };
    const auto first=send(0,10,500000000);
    ASSERT_EQ(first->instances.size(),1u);
    EXPECT_FALSE(first->instances.front().show_trail);
    EXPECT_LT(first->instances.front().speed,0);
    const auto second=send(1,11,1000000000);
    ASSERT_EQ(second->instances.size(),1u);
    EXPECT_TRUE(second->instances.front().show_trail);
    EXPECT_FLOAT_EQ(second->instances.front().speed,2);
    EXPECT_EQ(second->instances.front().history.size(),2u);
    EXPECT_TRUE(send(2,12,1000000000)->instances.empty());
    EXPECT_EQ(send(3,13,2000000000)->trails,0u);
    EXPECT_TRUE(frame.tracks.empty());
}

TEST(FreeView, ForecastRequiresFrameAndTimestamp) {
    PerceptionHistory history;
    GaussianPacket frame;
    frame.frame_id=8;
    frame.timestamp_ns=900;
    auto p=std::make_shared<core::PredictionPacket>();
    p->frame_id=8;
    p->timestamp_ns=899;
    EXPECT_TRUE(history.push(p));
    EXPECT_FALSE(history.sample(frame)->predictions);
    p->frame_id=frame.frame_id=9;
    p->timestamp_ns=frame.timestamp_ns;
    EXPECT_TRUE(history.push(p));
    EXPECT_EQ(history.sample(frame)->predictions,p);
    frame.frame_id=10;
    EXPECT_FALSE(history.sample(frame)->predictions);
}

TEST(FreeView, MovingBoxesCompensateEgoMotionAndReset) {
    PerceptionHistory history;
    GaussianPacket frame;
    auto& d=frame.tracks.emplace_back();
    d.x=10; d.w=4; d.l=2; d.h=1.5; d.track_id=3;
    EXPECT_TRUE(history.sample(frame)->moving.empty());
    frame.frame_id=1;
    frame.world_from_lidar[3]=2;
    d.x=8;
    EXPECT_TRUE(history.sample(frame)->moving.empty());
    frame.frame_id=2;
    d.x=9;
    auto overlay=history.sample(frame);
    ASSERT_EQ(overlay->moving.size(),1u);
    EXPECT_EQ(overlay->moving.front().history.size(),3u);
    EXPECT_FLOAT_EQ(overlay->moving.front().corners[0][0],9.f);
    frame.frame_id=3;
    frame.reset_map=true;
    EXPECT_TRUE(history.sample(frame)->moving.empty());
}

TEST(FreeView, LayerSwitchAndPathPixels) {
    Camera cam({{"view3d_perception",true},{"render3d_width",320},{"render3d_height",180}});
    Scene scene;
    scene.points=std::make_shared<Points>();
    auto overlay=std::make_shared<Perception>();
    overlay->path={{0,0,-1.8f},{10,0,-1.8f}};
    overlay->state=PlanState::Ready;
    scene.perception=overlay;
    EXPECT_EQ(cam.layers,Layers::All);
    cam.key('p');
    EXPECT_EQ(cam.layers,Layers::Path);
    const auto path=scene.render(cam,false);
    cam.key('p');
    EXPECT_EQ(cam.layers,Layers::Off);
    const auto plain=scene.render(cam,false);
    EXPECT_GT(cv::norm(plain.rowRange(50,180),path.rowRange(50,180),cv::NORM_INF),100);
    cam.key('p');
    EXPECT_EQ(cam.layers,Layers::All);
    overlay->state=PlanState::Infeasible;
    const auto blocked=scene.render(cam,false);
    EXPECT_EQ(cv::norm(plain.rowRange(50,180),blocked.rowRange(50,180),cv::NORM_INF),0);
}

TEST(FreeView, LocalMapPairsInEitherOrderAndRejectsWrongTime) {
    LocalMap overlay;
    auto scene=std::make_shared<Scene>(example());
    auto grid=std::make_shared<core::TemporalOccupancySnapshot>();
    grid->width=grid->height=grid->depth=1;
    grid->classes={9};
    auto map=std::make_shared<core::TemporalOccupancyPacket>();
    map->snapshot=grid;
    map->timestamp_ns=scene->pose.timestamp_ns=100;
    EXPECT_FALSE(overlay.pair(0,scene,nullptr,160));
    auto paired=overlay.pair(0,nullptr,map,160);
    ASSERT_TRUE(paired);
    EXPECT_EQ(paired->inset.size(),cv::Size(160,184));
    LocalMap native;
    native.native_incremental=true;
    native.show_inset=false;
    grid->surface_splats.push_back({1,2,3,.08,10,20,30});
    auto capture=std::make_shared<Scene>(example());
    capture->pose.timestamp_ns=100;
    EXPECT_FALSE(native.pair(0,nullptr,map,160));
    auto direct=native.pair(0,capture,nullptr,160);
    ASSERT_TRUE(direct && direct->measured);
    EXPECT_TRUE(direct->inset.empty());
    grid->surface_splats.clear();
    ASSERT_EQ(direct->measured->size(),1);
    EXPECT_EQ(direct->measured->front().r,10);
    EXPECT_FALSE(overlay.pair(1,nullptr,map,160));
    EXPECT_TRUE(overlay.pair(1,scene,nullptr,160));
    map->timestamp_ns++;
    EXPECT_FALSE(overlay.pair(2,scene,nullptr,160));
    EXPECT_THROW(overlay.pair(2,nullptr,map,160),std::runtime_error);
}

TEST(FreeView, RealityPresetsValidateSourceAndNetwork) {
    auto& factory=core::NodeFactory::instance();
    EXPECT_THROW(factory.create("bin_source",{{"replay_hz",-1}}),std::invalid_argument);
    EXPECT_THROW(factory.create("bin_source",{{"input_type","raw_udp"},{"replay_hz",10}}),
                 std::invalid_argument);
    EXPECT_NO_THROW(factory.create("bin_source",{{"input_type","bin"},{"replay_hz",10}}));
    EXPECT_THROW(factory.create("gaussian_map",{{"reality_view",true},{"reality_version",20}}),
                 std::invalid_argument);
    EXPECT_THROW(factory.create("gaussian_map",{{"reality_view",true},{"reality_version",17}}),
                 std::invalid_argument);
    EXPECT_THROW(Camera(nlohmann::json{{"view3d_environment_height",999}}),std::invalid_argument);
}

TEST(FreeView, TemporalReprojectionAccountsForRightwardCameraMotion) {
    TemporalResolve state;
    MeshView view{8,8,8,100,{}, {1,0,0,0,1,0,0,0,1},{}};
    cv::Mat img(8,8,CV_8UC3,cv::Scalar::all(100));
    img.at<cv::Vec3b>(3,4)={120,120,120};
    cv::Mat1f depth(8,8,4.f);
    state.resolve(view,img,depth,{},0,0);
    img.setTo(cv::Scalar::all(100));
    view.eye[0]=.5f;
    state.resolve(view,img,depth,{},1,0);
    EXPECT_GT(img.at<cv::Vec3b>(3,3)[0],100);
    EXPECT_EQ(img.at<cv::Vec3b>(3,4)[0],100);
}

TEST(FreeView, InvalidRatesRejected) {
    auto& factory=core::NodeFactory::instance();
    EXPECT_THROW(factory.create("gaussian_map",{{"map_hz",-1}}),std::invalid_argument);
    EXPECT_THROW(factory.create("free_view_visualizer",{{"video_path_3d","test.mp4"},
                 {"view3d_render_hz",500}}),std::invalid_argument);
    EXPECT_THROW(factory.create("free_view_visualizer",{{"video_path_3d","test.mp4"},
                 {"view3d_render_hz",30},{"view3d_history",1}}),std::invalid_argument);
}

TEST(FreeView, RealityViewLayerControlsAndClipping) {
    Camera cam({{"view3d_show_inset",false},{"view3d_path_only",true}});
    EXPECT_FALSE(cam.show_inset);
    EXPECT_EQ(cam.layers,Layers::Path);
    EXPECT_TRUE(badBridge(5,5.20f,10,540));
    EXPECT_FALSE(badBridge(5,5.01f,10,540));
    EXPECT_FALSE(badBridge(20,23,1,540));
    EXPECT_TRUE(badBridge(20,23,5,540));
    EXPECT_EQ(surfaceWeight(11,10,1),0.f);
    EXPECT_GT(lensWeight(200,400),lensWeight(0,400));
}

TEST(FreeView, RealityViewStaticHistoryIsBoundedAndReset) {
    BackgroundMemory history;
    CameraSurfaces s;
    s.reality=true;
    s.width=s.height=3;
    s.grids.emplace_back(9,SurfaceVertex{{8,0,0},8,{10,50,25}});
    core::EgoPosePacket pose;
    pose.valid=true;
    auto step=[&](){
        ++pose.frame_id;
        pose.timestamp_ns+=100000000;
        history.update(s,pose,{});
        EXPECT_TRUE(s.background.empty());
        return s.keyframes.size();
    };
    EXPECT_EQ(step(),0u);
    EXPECT_EQ(step(),1u);
    EXPECT_EQ(step(),2u);
    EXPECT_EQ(step(),3u);
    EXPECT_EQ(step(),3u);
    ++pose.frame_id;
    EXPECT_EQ(step(),0u);
    pose.timestamp_ns+=500000000;
    EXPECT_EQ(step(),0u);
    pose.reset_map=true;
    EXPECT_EQ(step(),0u);
}

TEST(FreeView, RealityViewOverlappingCamerasPreserveOcclusion) {
    auto cam=exampleCamera();
    auto scene=example();
    auto surface=std::make_shared<CameraSurfaces>();
    surface->reality=true;
    surface->width=surface->height=2;
    auto add=[&](float x,cv::Vec3b rgb) {
        surface->grids.push_back({{{x,2,2},4,rgb},{{x,-2,2},4,rgb},
                                   {{x,2,-2},4,rgb},{{x,-2,-2},4,rgb}});
    };
    add(-1,{30,90,150});
    add(-1,{90,110,70});
    add(1,{255,0,0});
    scene.surfaces=surface;
    const auto cpu=scene.render(cam,false);
    EXPECT_EQ(cpu.at<cv::Vec3b>(50,50),cv::Vec3b(60,100,110));
    if (cudaAvailable()) {
        const auto gpu=scene.render(cam,true);
        EXPECT_EQ(gpu.at<cv::Vec3b>(50,50),cv::Vec3b(60,100,110));
        EXPECT_LE(cv::norm(cpu,gpu,cv::NORM_INF),2);
    }
}

TEST(FreeView, TextureSamplesFullResolutionBgrOnBothPaths) {
    auto scene=example();
    auto s=std::make_shared<CameraSurfaces>();
    s->width=s->height=2; s->reality=true;
    s->grids.push_back({{{-1,2,2},4,{}},{{-1,-2,2},4,{}},{{-1,2,-2},4,{}},{{-1,-2,-2},4,{}}});
    s->pixels.emplace_back(8,8);
    for (int y=0;y<8;++y) for (int x=0;x<8;++x)
        s->pixels[0](y,x)={uchar(20*x),uchar(10*y),100};
    scene.surfaces=s;
    auto cpu=scene.render(exampleCamera(),false);
    EXPECT_EQ(cpu.at<cv::Vec3b>(50,50),cv::Vec3b(70,35,100));
    if (cudaAvailable()) {
        EXPECT_LE(cv::norm(cpu,scene.render(exampleCamera(),true),cv::NORM_INF),2);
    }
}


TEST(FreeView, StaticAtlasKeepsMeasuredPatchesMasksGuttersAndExpires) {
    ViewHistory history;
    CameraSurfaces s;
    s.version=33;
    s.width=s.height=8;
    s.grids.emplace_back(64,SurfaceVertex{{0,0,5},5,{120,90,70},SurfaceVertex::Structure});
    s.pixels.emplace_back(32,32,cv::Vec3b(120,90,70));
    core::CameraColorObservation cam;
    cam.projection={1,0,0,0,0,1,0,0,0,0,1,0};
    core::EgoPosePacket pose;
    pose.valid=true;
    auto update=[&] {
        pose.timestamp_ns=300000000ULL*(++pose.frame_id);
        history.update(s,pose,{cam});
    };
    update();
    EXPECT_FALSE(s.atlas);
    s.grids[0][0].kind=SurfaceVertex::Traffic;
    s.pixels[0]=cv::Mat3b(32,32,cv::Vec3b(2,3,4));
    update();
    ASSERT_TRUE(s.atlas);
    auto page=s.atlas;
    EXPECT_EQ(page->pixels(1,1),cv::Vec3b(120,90,70));
    EXPECT_FLOAT_EQ(page->grid[6].camera_z,5);
    EXPECT_FLOAT_EQ(page->grid[7].camera_z,0);
    for (int i=0;i<15;++i) update();
    EXPECT_FALSE(s.atlas);
    EXPECT_EQ(page->pixels(1,1),cv::Vec3b(120,90,70));
    s.grids[0][0].kind=SurfaceVertex::Structure;
    update();
    update();
    ASSERT_TRUE(s.atlas);
    pose.reset_map=true;
    update();
    EXPECT_FALSE(s.atlas);
}

TEST(FreeView, StaticAtlasBalancesOnlyDepthConsistentOverlap) {
    core::CameraColorObservation cam;
    cam.projection={1,0,0,0,0,1,0,0,0,0,1,0};
    cv::Mat3b left(160,160,cv::Vec3b::all(100)),right(160,160,cv::Vec3b::all(120));
    for (bool aligned:{true,false}) {
        CameraSurfaces s;
        s.width=s.height=40;
        s.version=33;
        s.pixels={left,right};
        s.grids.emplace_back(1600,SurfaceVertex{{0,0,5},5,cv::Vec3b::all(100),SurfaceVertex::Structure});
        const float z=aligned?5.f:9.f;
        s.grids.emplace_back(1600,SurfaceVertex{{0,0,z},z,cv::Vec3b::all(120),SurfaceVertex::Structure});
        ViewHistory history;
        core::EgoPosePacket pose;
        pose.valid=true;
        history.update(s,pose,{cam,cam});
        EXPECT_EQ(left(0,0)[0],100);
        EXPECT_EQ(right(0,0)[0],120);
        EXPECT_EQ(s.pixels[0](0,0)[0]>100,aligned);
        EXPECT_EQ(s.pixels[1](0,0)[0]<120,aligned);
    }
}


TEST(FreeView, HistoricalViewsSelectClosestPoseAndReset) {
    ViewHistory memory;
    CameraSurfaces s;
    s.width=s.height=4; s.version=24;
    s.grids.emplace_back(16,SurfaceVertex{{0,0,5},5,{10,20,30}});
    s.grids[0][3].kind=SurfaceVertex::Traffic;
    core::CameraColorObservation cam;
    cam.projection={1,0,0,0,0,1,0,0,0,0,1,0};
    core::EgoPosePacket pose;
    pose.valid=true;
    for (int i=0;i<21;++i) {
        pose.frame_id=i;
        pose.transform[3]=i;
        pose.timestamp_ns=100000000ULL*i;
        memory.update(s,pose,{cam});
    }
    ASSERT_EQ(s.candidates.size(),16u);
    const auto pair=s.select({13,0,0},{0,0,1});
    ASSERT_EQ(pair.size(),2u);
    EXPECT_FLOAT_EQ(pair.front()->eye[0],13);
    EXPECT_EQ(pair[0]->grid[3].camera_z,0);
    EXPECT_EQ(s.grids[0][3].camera_z,5);
    EXPECT_TRUE(s.select({13,0,0},{0,0,-1}).empty());
    pose.reset_map=true;
    memory.update(s,pose,{cam});
    EXPECT_TRUE(s.candidates.empty());
}

TEST(FreeView, ScanWindowTransformsRemovesTracksAndExpires) {
    ScanWindow window;
    core::EgoPosePacket pose;
    pose.valid=true;
    core::Detection b{};
    b.x=10; b.l=b.w=b.h=1;
    EXPECT_TRUE(window.update({{10,0,0,1},{7,1,0,1},{7,1,0,1}},pose,{b},1.84).empty());
    pose.transform[3]=1;
    ++pose.frame_id; pose.timestamp_ns+=100000000;
    auto cloud=window.update({},pose,{},1.84);
    ASSERT_EQ(cloud.size(),1u);
    EXPECT_FLOAT_EQ(cloud[0].x,6);
    ++pose.frame_id; pose.timestamp_ns+=100000000;
    b.x=6;b.y=1;
    EXPECT_TRUE(window.update({},pose,{b},1.84).empty());
    ++pose.frame_id; pose.timestamp_ns+=3000000000ULL;
    EXPECT_TRUE(window.update({},pose,{},1.84).empty());
}

TEST(FreeView, FusedVoxelProjectionLabelsOnlyInBounds) {
    CameraSurfaces s;
    s.width=s.height=2;
    s.grids.push_back({{{.5,.5,.5},4,{}},{{1.5,.5,.5},4,{}},{{.5,1.5,.5},4,{}},{{-.01,.5,.5},4,{}}});
    core::OccupancyPacket o;
    o.width=o.height=2; o.depth=1; o.origin_x=o.origin_y=o.origin_z=0;
    o.voxel_size=1;
    o.classes={15,13,1,18};
    core::CameraColorObservation cam;
    cam.projection={1,0,0,0,0,1,0,0,0,0,1,0};
    auto counts=s.segment(o,core::identityTransform(),{cam});
    EXPECT_EQ(counts[SurfaceVertex::Foliage],1u);
    EXPECT_EQ(counts[SurfaceVertex::Structure],1u);
    EXPECT_EQ(counts[SurfaceVertex::Traffic],1u);
    EXPECT_EQ(s.grids[0][3].kind,SurfaceVertex::Default);
}


TEST(FreeView, DynamicRecoveryRequiresConsistentWorldMotionAndLiveBox) {
    CameraSurfaces s;
    s.version=34;
    VehicleTextureMemory memory;
    core::Detection car{};
    car.track_id=7; car.w=4; car.l=car.h=2;
    core::EgoPosePacket pose;
    pose.valid=true;
    auto step=[&](float x,bool seen,const Points& points) {
        ++pose.frame_id;
        pose.timestamp_ns+=100000000;
        // Ego moves 1 m per tick. The moving object's relative X stays fixed.
        pose.transform[3]=float(pose.frame_id);
        car.x=x;
        std::vector<core::Detection> boxes;
        if (seen) boxes.push_back(car);
        s.setOccluders(pose.transform,boxes);
        return memory.update(s,pose,points,5);
    };
    step(10,true,{{9,0,0,.06f,80,90,100}});
    EXPECT_EQ(step(10,true,{}),1u);
    EXPECT_EQ(step(10,false,{}),0u);
    EXPECT_TRUE(s.occluders.empty());
    car.rt=float(CV_PI);
    EXPECT_EQ(step(10,true,{}),1u);
    ASSERT_EQ(s.occluders[0].model.size(),1u);
    EXPECT_NEAR(s.occluders[0].model[0].x,13,.001);
    // A jump inside the legacy 6 m gate must not transfer old colours.
    EXPECT_EQ(step(13,true,{}),0u);
    EXPECT_TRUE(s.occluders[0].model.empty());
}

TEST(FreeView, DynamicOverlapRejectsAmbiguousSamplesIncludingHistory) {
    CameraSurfaces s;
    s.version=34;
    VehicleTextureMemory memory;
    core::Detection a{};
    a.track_id=7; a.x=10; a.w=4; a.l=a.h=2;
    auto b=a;
    b.track_id=9; b.x=12;
    core::EgoPosePacket pose;
    pose.valid=true;
    auto step=[&](std::vector<core::Detection> boxes,const Points& points) {
        ++pose.frame_id;
        pose.timestamp_ns+=100000000;
        s.setOccluders(pose.transform,boxes);
        memory.update(s,pose,points,5);
    };
    step({a},{{11,0,0,.06f,255,0,0}});
    step({a,b},{{11,0,0,.06f,0,255,0},{13,0,0,.06f,0,0,255}});
    EXPECT_TRUE(s.occluders.at(0).model.empty());
    ASSERT_EQ(s.occluders.at(1).model.size(),1u);
    EXPECT_EQ(s.occluders[1].model[0].b,255);
    step({a},{});
    ASSERT_EQ(s.occluders.at(0).model.size(),1u);
    EXPECT_EQ(s.occluders[0].model[0].r,255);
}

TEST(FreeView, DynamicForegroundHidesAndRepeatedFreeSpaceRemovesHistory) {
    CameraSurfaces s;
    s.version=34;
    VehicleTextureMemory memory;
    core::Detection box{};
    box.track_id=2; box.x=10; box.w=4; box.l=box.h=2;
    core::EgoPosePacket pose;
    pose.valid=true;
    auto step=[&](const Points& points) {
        ++pose.frame_id;
        pose.timestamp_ns+=100000000;
        s.setOccluders(pose.transform,{box});
        memory.update(s,pose,points,8);
        return s.occluders[0].model.size();
    };
    EXPECT_EQ(step({{9,0,0,.06f,100,0,0}}),1u);
    EXPECT_EQ(step({{6,0,0,.06f,0,0,0}}),0u);
    EXPECT_EQ(step({}),1u);
    EXPECT_EQ(step({{16,0,0,.06f,0,0,0}}),0u);
    EXPECT_EQ(step({{16,0,0,.06f,0,0,0}}),0u);
    EXPECT_EQ(step({}),0u);
}

TEST(FreeView, DynamicRgbdCannotReplaceFreshMeasuredTexture) {
    CameraSurfaces s;
    s.version=34;
    VehicleTextureMemory memory;
    core::Detection box{};
    box.track_id=7; box.x=10; box.w=4; box.l=box.h=2;
    core::EgoPosePacket pose;
    pose.valid=true;
    auto step=[&](const Points& points) {
        ++pose.frame_id;
        pose.timestamp_ns+=100000000;
        s.setOccluders(pose.transform,{box});
        memory.update(s,pose,points,5);
    };
    step({{8.5f,0,0,.06f,100,0,0}});
    s.grids={{{{8.5f,0,0},8.5f,{255,0,0},SurfaceVertex::Traffic}}};
    step({});
    ASSERT_EQ(s.occluders[0].model.size(),1u);
    EXPECT_EQ(s.occluders[0].model[0].r,100);
    pose.reset_map=true;
    step({});
    ASSERT_EQ(s.occluders[0].model.size(),1u);
    EXPECT_EQ(s.occluders[0].model[0].b,255);
    pose.reset_map=false;
    s.grids.clear();
    step({});
    ASSERT_EQ(s.occluders[0].model.size(),1u);
    step({});
    EXPECT_TRUE(s.occluders[0].model.empty());
}

TEST(FreeView, ObjectModelFollowsTrackWithoutLeakingBetweenClasses) {
    VehicleTextureMemory memory;
    core::EgoPosePacket pose;
    pose.valid=true;
    CameraSurfaces s;
    s.version=25;
    core::Detection b{};
    b.track_id=5;b.x=8;b.l=2;b.w=4;b.h=2;
    auto step=[&](const Points& measured) {
        ++pose.frame_id;
        pose.timestamp_ns+=100000000;
        s.setOccluders(pose.transform,{b});
        memory.update(s,pose,measured,5);
    };
    step({{9,0,0,.06f,120,90,60}});
    b.x=9;
    step({});
    ASSERT_EQ(s.occluders[0].model.size(),1u);
    EXPECT_FLOAT_EQ(s.occluders[0].model[0].x,10);
    b.class_id=2;
    step({});
    EXPECT_TRUE(s.occluders[0].model.empty());
}

TEST(FreeView, MultiViewModelMatchesExportAndRejectsCorruption) {
    auto path=std::filesystem::path(__FILE__).parent_path().parent_path().parent_path().parent_path()/
              "assets/reality/multiview.json";
    std::ifstream input(path);
    ASSERT_TRUE(input);
    auto model=nlohmann::json::parse(input);
    SceneDecoder decoder(model);
    auto features=model["check"]["features"].get<std::array<float,64>>();
    Splat g{0,0,1,.08f,100,120,150};
    features[3]=1;
    decoder.apply(g,features.data());
    EXPECT_FLOAT_EQ(g.z,1);
    EXPECT_GT(g.radius,0);
    EXPECT_GE(g.normal_scale,.06f);
    model["check"]["expected"][0]=123;
    EXPECT_THROW((void)SceneDecoder(model),std::invalid_argument);
}

TEST(FreeView, CudaTextureAndRoadVisibility) {
    if (!cudaAvailable()) GTEST_SKIP() << "no CUDA device";
    auto cam=exampleCamera();
    auto scene=example();
    auto surface=std::make_shared<CameraSurfaces>();
    surface->width=surface->height=2;
    surface->grids.push_back({{{-1,2,2},4,{12,165,91}},{{-1,-2,2},4,{12,165,91}},
                               {{-1,2,-2},4,{12,165,91}},{{-1,-2,-2},4,{12,165,91}}});
    scene.surfaces=surface;
    EXPECT_EQ(scene.render(cam,true).at<cv::Vec3b>(50,50),cv::Vec3b(12,165,91));
    surface->road=cv::Mat4b(2,2,cv::Vec4b(175,25,15,1));
    surface->road_to_world=cv::Matx43f(0,0,-2, -2,0,1, 0,-2,1, 0,0,1);
    auto cpu=scene.render(cam,false);
    auto gpu=scene.render(cam,true);
    EXPECT_EQ(gpu.at<cv::Vec3b>(50,50),cv::Vec3b(175,25,15));
    EXPECT_LE(cv::norm(cpu,gpu,cv::NORM_INF),1);
}

TEST(FreeView, CudaReprojectsCachedGeometryAndHandlesReplay) {
    if (!cudaAvailable()) GTEST_SKIP() << "no CUDA device";
    auto camera=exampleCamera();
    auto first=example();
    first.upload_id=101;
    const auto initial=first.render(camera,true);
    camera.azimuth=0;
    const auto moved=first.render(camera,true);
    EXPECT_GT(cv::norm(initial,moved,cv::NORM_INF),100);
    EXPECT_LE(cv::norm(moved,first.render(camera,false),cv::NORM_INF),1);

    // A second snapshot can have the same frame number and point count.
    auto second=first;
    second.upload_id=102;
    second.points=std::make_shared<Points>(Points{{3,0,0,.5f,0,255,0},{0,0,0,.5f,0,255,0}});
    EXPECT_EQ(second.render(camera,true).at<cv::Vec3b>(50,50),cv::Vec3b(0,255,0));
    EXPECT_LE(cv::norm(moved,first.render(camera,true),cv::NORM_INF),1);
}

TEST(FreeView, CudaTextureWithoutPointsAndMapOcclusion) {
    if (!cudaAvailable()) GTEST_SKIP() << "no CUDA device";
    auto camera=exampleCamera();
    auto scene=example();
    auto surface=std::make_shared<CameraSurfaces>();
    surface->width=surface->height=2;
    surface->grids.push_back({{{4,2,2},4,{12,165,91}},{{4,-2,2},4,{12,165,91}},
                               {{4,2,-2},4,{12,165,91}},{{4,-2,-2},4,{12,165,91}}});
    scene.surfaces=surface;
    scene.points=std::make_shared<Points>();
    scene.upload_id=103;
    EXPECT_EQ(scene.render(camera,true).at<cv::Vec3b>(50,50),cv::Vec3b(12,165,91));
    EXPECT_LE(cv::norm(scene.render(camera,true),scene.render(camera,false),cv::NORM_INF),1);
    // Isolated splats are intentionally filtered as cracks. Use a supported
    // foreground patch to verify that the more distant texture stays hidden.
    auto patch=std::make_shared<Points>();
    for (int y=-10;y<=10;++y)
        for (int z=-10;z<=10;++z)
            patch->push_back({0,.05f*y,.05f*z,.1f,255,0,0});
    scene.points=patch;
    scene.upload_id=104;
    const auto cpu=scene.render(camera,false);
    EXPECT_EQ(cpu.at<cv::Vec3b>(50,50),cv::Vec3b(0,0,255));
    EXPECT_LE(cv::norm(scene.render(camera,true),cpu,cv::NORM_INF),1);
}

TEST(FreeView, CudaMatchesCpu) {
    if (!cudaAvailable()) GTEST_SKIP() << "no CUDA device";
    auto scene=example();
    auto camera=exampleCamera();
    EXPECT_LE(cv::norm(scene.render(camera,true),scene.render(camera,false),cv::NORM_INF),1);
    camera.ego_vehicle=true;
    camera.supersample=2;
    EXPECT_LE(cv::norm(scene.render(camera,true),scene.render(camera,false),cv::NORM_INF),1);
}

TEST(FreeView, JointDepthUsesTranslatedOpticalZAndRejectsMixedFootprints) {
    cv::Mat3b rgb(32,32,cv::Vec3b(32,52,16));
    const auto a=pinhole(rgb);
    auto b=a;
    b.projection[3]=-16; b.projection[7]=-16; b.projection[11]=-1;
    cv::Mat1w depth(16,8,ushort(500));
    depth.rowRange(8,16).setTo(412);
    auto fuse=[&] { return buildSurfaces({a,b},{},core::identityTransform(),depth,1.84f,true,42); };
    const auto supported=fuse();
    EXPECT_GT(supported.depth_stats.cross_view,0u);
    EXPECT_GT(supported.grids[0][19].camera_z,5.f);
    EXPECT_LT(supported.grids[0][19].camera_z,5.12f);
    // Grid (3,2) projects to (2.84,1.59) in b. A foreground tap
    // invalidates this footprint even when the nearest neighbour matches.
    depth(8+1,2)=200;
    const auto mixed=fuse();
    EXPECT_FLOAT_EQ(mixed.grids[0][19].camera_z,5.f);
    EXPECT_GT(mixed.depth_stats.rejected,0u);
}

TEST(FreeView, JointDepthPreservesLiveRaysAndRejectsContradictoryViews) {
    cv::Mat3b rgb(32,32,cv::Vec3b(32,52,16));
    const auto a=pinhole(rgb);
    cv::Mat1w depth(24,8,ushort(500));
    depth.rowRange(8,16).setTo(520);
    depth.rowRange(16,24).setTo(480);
    auto fuse=[&](std::vector<core::PointXYZI> points) {
        return buildSurfaces({a,a,a},points,core::identityTransform(),depth,1.84f,true,42);
    };
    EXPECT_FLOAT_EQ(fuse({}).grids[0][19].camera_z,5.f);
    depth.rowRange(16,24).setTo(510);
    const float combined=fuse({}).grids[0][19].camera_z;
    EXPECT_GT(combined,5.f);
    EXPECT_LT(combined,5.2f);
    depth.rowRange(8,16).setTo(510);
    depth.rowRange(16,24).setTo(520);
    EXPECT_NEAR(fuse({}).grids[0][19].camera_z,combined,1.e-6f);
    const core::PointXYZI lidar{5,.78125f,2.03125f,0};
    EXPECT_FLOAT_EQ(fuse({lidar}).grids[0][19].camera_z,5.f);
}

TEST(FreeView, JointDepthRejectsPoorRoundTripAndMismatchedTexture) {
    cv::Mat3b rgb(32,32,cv::Vec3b(32,52,16)),other=rgb.clone();
    const auto a=pinhole(rgb);
    auto b=pinhole(other);
    cv::Mat1w depth(16,8,ushort(500));
    depth.rowRange(8,16).setTo(520);
    auto fuse=[&] { return buildSurfaces({a,b},{},core::identityTransform(),depth,1.84f,true,42); };
    EXPECT_GT(fuse().grids[0][19].camera_z,5.f);
    other.setTo(cv::Scalar::all(255));
    EXPECT_FLOAT_EQ(fuse().grids[0][19].camera_z,5.f);
    other.setTo(cv::Scalar(32,52,16));
    // Alter the principal point together with the lateral baseline.
    // The plane at 5 m aligns perfectly, but a 5.2 m point maps back
    // 100 * .2 / 5.2 = 3.85 pixels away from the source.
    b.projection[0]+=100;
    b.projection[3]-=500;
    EXPECT_FLOAT_EQ(fuse().grids[0][19].camera_z,5.f);
}



TEST(FreeView, RigidBodyFitsSlantedMeasuredSurfaceAndPreservesAppearanceEdges) {
    auto render=[](int version) {
        CameraSurfaces s;
        s.version=version;
        VehicleTextureMemory memory;
        core::EgoPosePacket pose;
        pose.valid=true;
        core::Detection car{};
        car.track_id=4; car.x=10; car.w=4; car.l=car.h=2;
        s.setOccluders(pose.transform,{car});
        Points returns;
        for (int y=-1;y<=1;++y) for (int z=-1;z<=1;++z) {
            Splat p{8.4f+.05f*z,.1f*y,.1f*z,.05f,105,105,105};
            if (!y && !z) p.r=245;
            returns.push_back(p);
        }
        memory.update(s,pose,returns,5);
        return s.occluders.front().model;
    };
    const auto legacy=render(42);
    const auto fitted=render(43);
    ASSERT_EQ(legacy.size(),9u);
    ASSERT_EQ(fitted.size(),9u);
    for (const auto& p:legacy) EXPECT_FLOAT_EQ(p.normal_scale,.55f);
    bool center=false;
    for (const auto& p:fitted) {
        EXPECT_NEAR(p.x,8.4f+.5f*p.z,.0001f);
        if (p.y!=0 || p.z!=0) continue;
        center=true;
        EXPECT_LT(p.normal_scale,.4f);
        EXPECT_NEAR(p.nx,-114,1);
        EXPECT_NEAR(p.nz,57,1);
        EXPECT_EQ(p.r,245);
    }
    EXPECT_TRUE(center);
}

TEST(FreeView, RigidBodyCorrectsOnlySupportedRgbdAndLeavesTrackMemoryUntouched) {
    CameraSurfaces s;
    s.version=43;
    VehicleTextureMemory memory;
    core::EgoPosePacket pose;
    pose.valid=true;
    core::Detection car{};
    car.track_id=8; car.x=10; car.w=4; car.l=car.h=2;
    Points returns;
    for (int y=-1;y<=1;++y) for (int z=-1;z<=1;++z)
        if (y || z) returns.push_back({8.4f,.1f*y,.1f*z,.05f,100,100,100});
    s.grids={{{{8.425f,0,0},8.425f,{120,100,100},SurfaceVertex::Traffic}}};
    auto step=[&](const Points& measured) {
        ++pose.frame_id;
        pose.timestamp_ns+=100000000;
        s.setOccluders(pose.transform,{car});
        memory.update(s,pose,measured,5);
    };
    step(returns);
    ASSERT_EQ(s.occluders.front().model.size(),9u);
    for (const auto& p:s.occluders.front().model) {
        // Fitting along the normal can also move the centre laterally by
        // a sub-millimetre amount. Identify the central sample spatially.
        if (std::abs(p.y)<.01f && std::abs(p.z)<.01f) {
            EXPECT_NEAR(p.x,8.4f,.003f);
            EXPECT_LT(p.b,120);
            EXPECT_GT(p.b,100);
        } else EXPECT_NEAR(p.x,8.4f,.0001f);
    }
    // A foreground beam hides each LiDAR neighbor while leaving the
    // center ray unoccluded. With no support the original estimate returns.
    s.grids.clear();
    for (auto& p:returns) {p.x*=.5f;p.y*=.5f;p.z*=.5f;}
    step(returns);
    ASSERT_EQ(s.occluders.front().model.size(),1u);
    EXPECT_NEAR(s.occluders.front().model.front().x,8.425f,.0001f);
    EXPECT_EQ(s.occluders.front().model.front().b,120);
}

TEST(FreeView, RigidBodyRejectsCollinearOrUnanchoredTangentFits) {
    VehicleSurface body;
    VehicleSurface::Patch patch;
    body.reset({4,2,2},5);
    for (int i=-2;i<=2;++i)
        body.observe({-1.6f,.09f*i,0},{110,110,110},1,true);
    EXPECT_FALSE(body.fit({-1.6f,0,0},{110,110,110},patch));
    body.reset({4,2,2},9);
    for (int y=-1;y<=1;++y) for (int z=-1;z<=1;++z)
        body.observe({-1.6f,.1f*y,.1f*z},{110,110,110},1,!y&&!z);
    EXPECT_FALSE(body.fit({-1.6f,0,0},{110,110,110},patch));
}

TEST(FreeView, AtlasPhotometricConsensusPreservesDetailAndRawFrames) {
    core::CameraColorObservation cam;
    cam.projection={8,0,0,0,0,8,0,0,0,0,1,0};
    for (int version:{41,44}) {
        ViewHistory history;
        CameraSurfaces s;
        s.version=version;
        s.width=s.height=8;
        s.grids.emplace_back();
        for (int y=0;y<8;++y) for (int x=0;x<8;++x)
            s.grids[0].push_back({{(4*x+1.5f)*5/8,(4*y+1.5f)*5/8,5},5,
                                  {100,100,100},SurfaceVertex::Structure});
        core::EgoPosePacket pose;
        pose.valid=true;
        auto update=[&](uchar value) {
            s.pixels={cv::Mat3b(32,32,cv::Vec3b::all(value))};
            s.pixels[0](0,0)=cv::Vec3b::all(value+30);
            pose.timestamp_ns=300000000ULL*(++pose.frame_id);
            history.update(s,pose,{cam});
        };
        update(120);
        update(100);
        ASSERT_TRUE(s.atlas);
        const auto first=s.atlas;
        update(100);
        ASSERT_TRUE(s.atlas);
        const int expected=version>=44?107:100;
        EXPECT_EQ(s.atlas->pixels(1,1)[0],expected);
        EXPECT_EQ(s.atlas->pixels(0,0)[0],expected+30);
        EXPECT_EQ(s.atlas->grid[0].bgr[0],expected);
        EXPECT_EQ(first->pixels(1,1)[0],120);
        EXPECT_EQ(s.candidates.back()->pixels(1,1)[0],100);
        update(100);
        EXPECT_EQ(s.atlas->pixels(1,1)[0],100);
    }
}

TEST(FreeView, AtlasRejectsOcclusionAndInconsistentStaticDepth) {
    TextureFrame view;
    view.project_rays=cv::Matx33f(8,0,0,0,8,0,0,0,1);
    view.eye={0,0,0};
    view.pixels=cv::Mat3b(32,32,cv::Vec3b::all(120));
    view.grid.assign(64,SurfaceVertex{{8,8,5},5,{},SurfaceVertex::Structure});
    auto now=view;
    now.pixels=cv::Mat3b(32,32,cv::Vec3b::all(100));
    const auto center=now.grid[0];
    EXPECT_EQ(atlas::correction(now,view,0,0),cv::Vec3i(7,7,7));
    for (auto& p:view.grid) p.camera_z=3;
    EXPECT_EQ(atlas::correction(now,view,0,0),cv::Vec3i{});
    EXPECT_FALSE(atlas::contradicted(center,view));
    for (auto& p:view.grid) p.camera_z=9;
    EXPECT_TRUE(atlas::contradicted(center,view));
    for (auto& p:view.grid) p.kind=SurfaceVertex::Traffic;
    EXPECT_FALSE(atlas::contradicted(center,view));
    for (auto& p:view.grid) p.camera_z=5;
    EXPECT_EQ(atlas::correction(now,view,0,0),cv::Vec3i{});
}


TEST(FreeView, TemporalCudaMatchesMaskedMotionAndClearsBetweenStreams) {
    if (!cudaAvailable()) GTEST_SKIP();
    TemporalResolve host,device,other;
    MeshView view{48,32,40,100,{}, {1,0,0,0,1,0,0,0,1},{}};
    for (int tick=0;tick<5;++tick) {
        cv::Mat a(32,48,CV_8UC3,cv::Scalar::all(100+tick*7));
        cv::Mat1f z(32,48,5.f),mask(32,48,1.e30f);
        z.col(6+tick).setTo(3.f);
        mask.col(10+tick).setTo(3.f);
        cv::Mat b=a.clone();
        view.eye[0]=tick*.125f;
        int id=tick==4 ? 7:tick;
        host.resolve(view,a,z,mask,id,0,true,false);
        device.resolve(view,b,z,mask,id,0,true,true);
        EXPECT_TRUE(device.device);
        EXPECT_TRUE(device.rgb.empty());
        EXPECT_LE(cv::norm(a,b,cv::NORM_INF),1);
        if (tick==1) {
            EXPECT_LT(b.at<cv::Vec3b>(4,2)[0],107);
            EXPECT_EQ(b.at<cv::Vec3b>(4,11)[0],107);
            cv::Mat clean(32,48,CV_8UC3,cv::Scalar::all(123));
            other.resolve(view,clean,z,{},id,0,true,true);
            EXPECT_EQ(clean.at<cv::Vec3b>(4,2)[0],123);
        }
        if (tick==4) { EXPECT_EQ(b.at<cv::Vec3b>(4,4)[0],128); }
    }
    view.width=24;
    cv::Mat small(32,24,CV_8UC3,cv::Scalar::all(124));
    device.resolve(view,small,cv::Mat1f(32,24,5.f),{},8,0,true,true);
    EXPECT_EQ(small.at<cv::Vec3b>(3,5)[0],124);
    device.resolve(view,small,cv::Mat1f(32,24,5.f),{},9,0,true,false);
    EXPECT_FALSE(device.device);
    EXPECT_FALSE(device.rgb.empty());
}

TEST(FreeView, OnlineHeadPredictsBeforeSeeingTheNextViewAndRejectsOcclusion) {
    OnlineRadiance model;
    DecoderBatch::Row row{};
    row[8]=.25f; row[10]=1;
    for(int i=0;i<3;++i) row[24+i]=110.f/255;
    Surface grid(16,SurfaceVertex{{0,0,0},8,{110,110,110},SurfaceVertex::Smooth});
    cv::Matx34f projection(1,0,6,0, 0,1,6,0, 0,0,1,0);
    auto blocked=[](cv::Vec3f) {return false;};
    auto emit=[&] {
        Splat p{};
        for(int i=0;i<20;++i) {
            p={0,0,8,.08f,100,100,100};
            model.adapt(p,row,12*i);
        }
        return p;
    };
    EXPECT_EQ(emit().r,100);
    model.observe(grid,4,4,projection,[](cv::Vec3f){return true;});
    EXPECT_EQ(model.stats.pairs,0);
    EXPECT_EQ(emit().r,100);
    grid[5].camera_z=4;
    model.observe(grid,4,4,projection,blocked);
    EXPECT_EQ(model.stats.pairs,0);
    grid[5].camera_z=8;
    grid[5].kind=SurfaceVertex::Traffic;
    emit();
    model.observe(grid,4,4,projection,blocked);
    EXPECT_EQ(model.stats.pairs,0);
    grid[5].kind=SurfaceVertex::Smooth;
    for (int step=0;step<30;++step) {
        emit();
        model.observe(grid,4,4,projection,blocked);
        ASSERT_EQ(model.stats.pairs,20);
    }
    EXPECT_LT(model.stats.after,model.stats.before);
    const auto p=emit();
    EXPECT_GT(p.r,104);
    EXPECT_LE(p.r,109);
    EXPECT_FLOAT_EQ(p.z,8.f);
    row[10]=0;
    EXPECT_EQ(emit().r,100);
    model=OnlineRadiance{};
    row[10]=1;
    EXPECT_EQ(emit().r,100);
}

TEST(FreeView, ExtendedGapsRequireTwoIndependentHistoricalColors) {
    CameraSurfaces s;
    s.version=44;
    for (int i=0;i<2;++i) {
        auto frame=std::make_shared<TextureFrame>();
        frame->forward={0,0,1}; frame->eye={2.f*i,0,0};
        frame->project_rays=cv::Matx33f(16,0,16,0,16,16,0,0,1);
        frame->pixels=cv::Mat3b(32,32,cv::Vec3b(50+10*i,80,90));
        frame->grid.resize(64);
        for (auto& p:frame->grid) p.camera_z=10;
        s.candidates.push_back(frame);
    }
    cv::Mat1f z(15,15,1.e30f),mask(15,15,2.f);
    z(7,1)=z(7,13)=10;
    mask(7,1)=mask(7,7)=mask(7,13)=1.e30f;
    cv::Mat3b img(15,15,cv::Vec3b(62,80,90));
    MeshView view{};
    view.width=view.height=15; view.focal=16;
    view.axes[0]=view.axes[4]=view.axes[8]=1;
    int dual=0,wide=0;
    auto sample=[&]{return resolveDisocclusions(s,view,z,mask,img,&dual,&wide);};
    EXPECT_EQ(sample(),1);
    EXPECT_EQ(dual,1);
    EXPECT_EQ(wide,1);
    EXPECT_GT(img(7,7)[0],50);
    EXPECT_LT(img(7,7)[0],60);
    EXPECT_GT(z(7,7),1.e20f);
    auto bad=std::make_shared<TextureFrame>(*s.candidates.back());
    bad->pixels=cv::Mat3b(32,32,cv::Vec3b(121,80,90));
    s.candidates.back()=bad;
    EXPECT_EQ(sample(),0);
    EXPECT_EQ(dual,0);
    s.candidates.pop_back();
    EXPECT_EQ(sample(),0);
}

TEST(FreeView, TemporalRejectsIncompatibleMatricesBeforeTransfer) {
    TemporalResolve state;
    cv::Mat img(8,8,CV_8UC3);
    MeshView view{};
    EXPECT_THROW(state.resolve(view,img,cv::Mat1f(4,4),{},0,0,true,true),cv::Exception);
    EXPECT_THROW(state.resolve(view,img,cv::Mat1f(8,8),cv::Mat1f(4,8),0,0,true,true),cv::Exception);
}


TEST(FreeView, PersistentGaussiansFuseInWorldAndRejectVisibilityConflicts) {
    PersistentScene memory;
    CameraSurfaces s;
    s.version=54;
    s.width=s.height=6;
    s.grids.resize(1);
    core::CameraColorObservation cam;
    cam.width=cam.height=24;
    cam.projection={10,24,0,0,10,0,-24,0,1,0,0,0};
    core::EgoPosePacket pose;
    pose.valid=true;
    Splat point{8.02f,0,0,.075f,100,100,100};
    point.nx=-127;
    auto step=[&](Points input,float depth,bool hole=false,
                  std::vector<core::Detection> boxes={}) {
        ++pose.frame_id;
        pose.timestamp_ns+=100000000;
        s.grids[0].assign(36,SurfaceVertex{{},depth,{100,100,100},SurfaceVertex::Smooth});
        if (hole) s.grids[0][14].camera_z=0;
        memory.update(input,s,{cam},pose,boxes);
        return input;
    };
    step({point,point},8);
    // Multiple input candidates from the same instant are not temporal support.
    EXPECT_TRUE(step({},8).empty());
    point.x=8.04f;
    point.r=120;
    auto current=step({point},8);
    EXPECT_EQ(memory.fused,1);
    ASSERT_EQ(current.size(),1u);
    EXPECT_LT(current.front().r,120);
    EXPECT_GT(current.front().r,100);
    pose.transform[3]=1;
    auto restored=step({},7,true);
    ASSERT_EQ(restored.size(),1u);
    EXPECT_NEAR(restored[0].x,8.04f,.025f);
    EXPECT_LT(restored[0].opacity,255);
    EXPECT_TRUE(step({},4).empty()); // hidden by a nearer foreground
    EXPECT_EQ(step({},7).size(),1u);
    EXPECT_TRUE(step({},10).empty()); // free-space evidence retires it
    EXPECT_EQ(memory.retained,0);
    EXPECT_TRUE(step({},7).empty());
    step({point},7);
    step({point},7);
    core::Detection car{};
    car.track_id=2;car.x=7;car.w=car.l=car.h=2;
    EXPECT_TRUE(step({},7,false,{car}).empty());
    EXPECT_EQ(memory.retained,0);
    EXPECT_TRUE(step({},7).empty());
    step({point},7);
    step({point},7);
    pose.timestamp_ns+=1000000000;
    EXPECT_TRUE(step({},7).empty());
    EXPECT_EQ(memory.retained,0);
    s.version=60;
    s.temporal_covariance=true;
    point.normal_scale=.15f;
    step({point},7);
    point.x+=.02f;
    point.nx=125;
    point.ny=20;
    auto fitted=step({point},7);
    ASSERT_EQ(fitted.size(),1u);
    EXPECT_EQ(memory.fused,1);
    EXPECT_FLOAT_EQ(fitted[0].x,point.x);
    EXPECT_LT(fitted[0].ny,point.ny);
    EXPECT_GT(fitted[0].normal_scale,.15f);
}

TEST(FreeView, PersistentGaussiansRequireOppositeRaySupportAndExpireWithoutRefresh) {
    PersistentScene memory;
    CameraSurfaces s;
    s.version=54;
    s.width=s.height=6;
    s.grids={Surface(36)};
    core::CameraColorObservation cam;
    cam.width=cam.height=24;
    cam.projection={10,24,0,0,10,0,-24,0,1,0,0,0};
    core::EgoPosePacket pose;
    pose.valid=true;
    Splat p{8,0,0,.075f,60,70,90};
    p.nx=-127;
    auto step=[&](Points input) {
        ++pose.frame_id;
        pose.timestamp_ns+=100000000;
        memory.update(input,s,{cam},pose,{});
        return input;
    };
    auto& grid=s.grids[0];
    grid[14]={{},8,{90,70,60},SurfaceVertex::Smooth};
    step({p});
    step({p});
    grid[13]=grid[14];
    grid[14].camera_z=0;
    EXPECT_TRUE(step({}).empty());
    grid[15]=grid[13];
    EXPECT_EQ(step({}).size(),1u);
    for (int n=0;n<8;++n) step({});
    EXPECT_EQ(memory.retained,0);
    EXPECT_TRUE(step({}).empty());
    grid[14]=grid[13];
    grid[14].kind=SurfaceVertex::Traffic;
    step({p});
    step({p});
    EXPECT_EQ(memory.retained,0);
}

TEST(FreeView, VehicleRegistrationCorrectsTrackJitterWithoutShiftingCurrentLidar) {
    CameraSurfaces s;
    s.version=55;
    core::EgoPosePacket pose;
    pose.valid=true;
    core::Detection car{};
    car.track_id=4; car.x=10; car.w=4; car.l=car.h=2;
    VehicleTextureMemory memory;
    auto step=[&](Points input) {
        ++pose.frame_id;
        pose.timestamp_ns+=100000000;
        s.setOccluders(pose.transform,{car});
        return memory.update(s,pose,input,5);
    };
    Points input;
    for (int i=-3;i<=3;++i)
        input.push_back({8.3f,.25f*i,0,.06f,110,110,110});
    step(input);
    // The tracker overestimates translation by 9 cm. Six distinct bins
    // agree on the visible face; one missing return follows the rigid fit.
    input.pop_back();
    car.x+=.39f;
    for (auto& p:input) p.x+=.30f;
    EXPECT_EQ(step(input),1u);
    ASSERT_EQ(s.occluders.front().model.size(),7u);
    for (const auto& p:s.occluders.front().model) EXPECT_NEAR(p.x,8.6f,.0001f);
}

TEST(FreeView, VehicleRegistrationRejectsConflictingAndUnderconstrainedReturns) {
    BodyRegistration registration({4,2,2});
    for (int i=-3;i<=3;++i) {
        registration.reference({-1.7f,.25f*i,0},{80,80,80});
        registration.observe({i>0?-1.61f:-1.79f,.25f*i,0},{80,80,80});
        if (i==0) { EXPECT_EQ(registration.solve(),cv::Vec3f{}); }
    }
    EXPECT_EQ(registration.solve(),cv::Vec3f{});
}


TEST(FreeView, JointOnlineDepthLearnsFromFutureScanAndProtectsDirectCells) {
    OnlineRadiance model;
    DecoderBatch::Row row{};
    row[4]=8;
    row[8]=8.f/35;
    row[10]=1;
    for(int k=0;k<3;++k) row[24+k]=100.f/255;
    Surface grid(16,SurfaceVertex{{0,0,0},8,{100,100,100},SurfaceVertex::Smooth});
    cv::Matx34f projection(1,0,6,0, 0,1,6,0, 0,0,1,0);
    cv::Mat1f raw(4,4,0.f);
    auto blocked=[](cv::Vec3f){return false;};
    auto emit=[&](bool anchor=false) {
        Splat p{};
        for(int i=0;i<20;++i) {
            p={0,0,anchor?8.06f:8.f,.08f,100,100,100};
            p.opacity=200;
            model.adapt(p,row,12*i,anchor);
        }
        return p;
    };
    // No prior predictions. A current scan cannot train on its own output.
    raw(1,1)=8.165f;
    model.observe(grid,4,4,projection,blocked,raw);
    EXPECT_EQ(model.stats.depth_pairs,0);
    EXPECT_FLOAT_EQ(emit().radius,.08f);
    raw(1,1)=4;
    model.observe(grid,4,4,projection,blocked,raw);
    EXPECT_EQ(model.stats.pairs,0);
    EXPECT_EQ(model.stats.depth_pairs,0);
    raw(1,1)=8.165f;
    emit();
    model.observe(grid,4,4,projection,[](cv::Vec3f){return true;},raw);
    EXPECT_EQ(model.stats.depth_pairs,0);
    for(int i=0;i<24;++i) {
        emit();
        model.observe(grid,4,4,projection,blocked,raw);
        ASSERT_EQ(model.stats.depth_pairs,20);
    }
    const auto p=emit();
    EXPECT_LT(p.radius,.08f);
    EXPECT_GE(p.radius,.0719f);
    EXPECT_LT(p.opacity,200);
    EXPECT_EQ(model.stats.tightened,20);
    model.observe(grid,4,4,projection,blocked,raw);
    const auto anchor=emit(true);
    EXPECT_FLOAT_EQ(anchor.z,8.f);
    EXPECT_FLOAT_EQ(anchor.radius,.08f);
    EXPECT_EQ(model.stats.anchors,20);
    EXPECT_EQ(model.stats.tightened,0);
    model.observe(grid,4,4,projection,blocked,raw);
    EXPECT_EQ(model.stats.depth_pairs,0);
    // A nearby hit in a different 4x4 cell must not act as supervision.
    raw(1,2)=8.165f;
    raw(1,1)=0;
    for(int i=0;i<10;++i) {
        emit();
        model.observe(grid,4,4,projection,blocked,raw);
        EXPECT_EQ(model.stats.depth_pairs,0);
        EXPECT_EQ(model.stats.pairs,20);
    }
    EXPECT_FLOAT_EQ(emit().radius,.08f);
}


TEST(FreeView, ContactShadowFollowsOrientedBoxOnlyOnVisibleGround) {
    CameraSurfaces s;
    s.plane={0,0,0};
    core::Detection b{};
    b.class_id=0; b.track_id=8; b.w=4; b.l=2; b.z=1; b.h=2;
    MeshView view{101,101,100,100,{0,0,10},{1,0,0,0,-1,0,0,0,-1},{}};
    cv::Mat1f depth(101,101,10.f);
    depth(50,49)=6;
    depth(50,50)=1.e30f;
    depth(50,51)=16;
    const auto original=depth.clone();
    auto draw=[&](int opacity) {
        s.setOccluders(core::identityTransform(),{b});
        s.occluders.front().model.resize(24);
        for (auto& p:s.occluders.front().model) p.opacity=uchar(opacity);
        cv::Mat3b img(101,101,cv::Vec3b(128,128,128));
        img(51,50)={15,15,15};
        sceneLight(s,view,depth,img);
        return img;
    };
    const auto strong=draw(210);
    for (int x=49;x<=51;++x) EXPECT_EQ(strong(50,x)[0],128);
    EXPECT_EQ(strong(51,50)[0],15);
    EXPECT_GE(strong(50,69)[0],110);
    EXPECT_LT(strong(50,69)[0],strong(50,72)[0]);
    EXPECT_LT(strong(50,72)[0],128);
    EXPECT_EQ(strong(50,76)[0],128);
    EXPECT_EQ(strong(72,50)[0],128);
    EXPECT_GT(draw(127)(50,69)[0],strong(50,69)[0]);
    b.rt=float(CV_PI/2);
    const auto rotated=draw(210);
    EXPECT_EQ(rotated(50,72)[0],128);
    EXPECT_LT(rotated(72,50)[0],128);
    b.z=1.65f;
    EXPECT_EQ(draw(210)(72,50)[0],128);
    EXPECT_EQ(cv::norm(depth,original,cv::NORM_INF),0);
}

TEST(FreeView, ContactShadowRejectsGrazingForegroundAndWeakSupport) {
    CameraSurfaces s;
    s.plane={0,0,0};
    core::Detection b{};
    b.track_id=3; b.class_id=0; b.x=20; b.w=4; b.l=2; b.h=2; b.z=1;
    s.setOccluders(core::identityTransform(),{b});
    MeshView view{101,101,100,100,{0,0,1},{0,-1,0,0,0,1,1,0,0},{}};
    cv::Mat1f depth(101,101,20.f);
    cv::Mat3b img(101,101,cv::Vec3b(100,100,100));
    sceneLight(s,view,depth,img);
    EXPECT_EQ(img(55,50)[0],100);
    s.occluders.front().model.resize(30);
    depth(55,50)=19;
    sceneLight(s,view,depth,img);
    EXPECT_EQ(img(55,50)[0],100);
    EXPECT_LT(img(55,52)[0],100);
}


TEST(FreeView, PackedObservedDepthMatchesDenseAndSparseNeighborhoods) {
    for (int stride:{1,3}) {
        cv::Mat1f reference(16,26,.1f),anchors(16,26,0.f),trustA,trustB;
        cv::Mat1b live(16,26,uchar(0)),blocked(16,26,uchar(0));
        cv::Mat3b rgb(16,26,cv::Vec3b(30,70,100));
        for (int y=0;y<reference.rows;++y) for (int x=0;x<reference.cols;++x) {
            const float z=(x<13 ? 8.5f : 15.f)+.012f*x+.009f*y;
            reference(y,x)=.93f/z;
            if ((x+y)%stride==0) {
                anchors(y,x)=z;
                if ((2*x+y)%5==0) live(y,x)=255;
            }
            if (x==7 && y>5) blocked(y,x)=255;
        }
        rgb(5,8)={255,255,255};
        auto fast=reference.clone();
        auto blockedB=blocked.clone();
        CameraSurfaces::DepthStats a{},b{};
        const auto n=observedDepth(reference,anchors,live,rgb,blocked,trustA,a);
        const auto m=observedDepth(fast,anchors,live,rgb,blockedB,trustB,b,true);
        ASSERT_GT(m,0u);
        EXPECT_EQ(n,m);
        EXPECT_EQ(a.live,b.live);
        EXPECT_LE(cv::norm(reference,fast,cv::NORM_INF),1.e-5);
        EXPECT_LE(cv::norm(trustA,trustB,cv::NORM_INF),2.e-5);
    }
}


TEST(FreeView, ObservedCudaParityWithBoundaryMasksAndResizedSlots) {
    if (!cudaAvailable()) GTEST_SKIP();
    for (int width:{41,67,19}) {
        const int height=29;
        cv::Mat1f observed(height,width,0.f),a(height,width,.11f),ta,tb;
        cv::Mat1b live(height,width,uchar(0)),blocked(height,width,uchar(0));
        cv::Mat3b rgb(height,width,cv::Vec3b(70,94,116));
        for (int y=0;y<height;++y) for (int x=0;x<width;++x) {
            const bool left=x<width/2;
            const float z=(left?7.f:15.f)+.02f*x+.008f*y;
            a(y,x)=(x+5*y)%17==0?0.f:.95f/z;
            if ((3*x+7*y)%5<2) observed(y,x)=z;
            if ((3*x+7*y)%5==0) live(y,x)=255;
            if (x==5 || x==6) blocked(y,x)=255;
            if (!left) rgb(y,x)={110,80,120};
        }
        auto b=a.clone();
        auto mask=blocked.clone();
        CameraSurfaces::DepthStats ref{},gpu{};
        const auto m=observedDepth(a,observed,live,rgb,blocked,ta,ref);
        const auto before=observedCudaCount();
        const auto n=observedDepth(b,observed,live,rgb,mask,tb,gpu,true);
        ASSERT_GT(observedCudaCount(),before);
        EXPECT_EQ(n,m);
        EXPECT_EQ(gpu.live,ref.live);
        EXPECT_EQ(gpu.temporal,ref.temporal);
        EXPECT_EQ(gpu.filled,ref.filled);
        EXPECT_LE(cv::norm(a,b,cv::NORM_INF),1.e-5);
        EXPECT_LE(cv::norm(ta,tb,cv::NORM_INF),2.e-5);
    }
}


TEST(FreeView, ResidentDisplayRejectsStaleMaskedAndRecirculatedDepth) {
    if (!cudaAvailable()) GTEST_SKIP();
    auto device=makeDisplayDevice();
    ASSERT_TRUE(device);
    DisplayBatch b{};
    b.camera={17,17,16,100,{}, {1,0,0,0,1,0,0,0,1},{}};
    GridVertex corners[]={{-2,2,5,5,30,90,130,0},{2,2,5,5,30,90,130,0},
                           {-2,-2,5,5,30,90,130,0},{2,-2,5,5,30,90,130,0}};
    const void* grids[]={corners};
    b.live={grids,1,2,2,nullptr,0,0,true};
    cv::Mat3b image(17,17);
    cv::Mat1f depth(17,17),mask(17,17,1.e30f);
    DisplayStats stats{};
    auto draw=[&](bool valid) {
        b.id=++b.frame;
        b.sample_us+=100000;
        for (auto& v:corners) v.camera_z=valid?5:0;
        return device->render(b,image.data,depth.ptr<float>(),stats);
    };
    b.past.cameras=1;
    EXPECT_FALSE(draw(true));
    b.past={};
    ASSERT_TRUE(draw(true));
    EXPECT_NEAR(depth(8,8),5.f,.01f);
    ASSERT_TRUE(draw(false));
    EXPECT_GT(stats.reprojected,0);
    EXPECT_NEAR(depth(8,8),5.f,.01f);
    for (int i=0;i<4;++i) ASSERT_TRUE(draw(false));
    EXPECT_EQ(stats.reprojected,0);
    EXPECT_EQ(stats.missing,17*17);
    ASSERT_TRUE(draw(true));
    mask(8,8)=4;
    b.limit=mask.ptr<float>();
    ASSERT_TRUE(draw(false));
    EXPECT_GE(depth(8,8),1.e20f);
    b.limit=nullptr;
    ASSERT_TRUE(draw(true));
    b.sample_us-=500000;
    ASSERT_TRUE(draw(false));
    EXPECT_EQ(stats.reprojected,0);
    ASSERT_TRUE(draw(true));
    b.sample_us+=800000;
    ASSERT_TRUE(draw(false));
    EXPECT_EQ(stats.reprojected,0);
    ASSERT_TRUE(draw(true));
    b.pose_source++;
    ASSERT_TRUE(draw(false));
    EXPECT_EQ(stats.reprojected,0);
    ASSERT_TRUE(draw(true));
    b.temporal=false;
    ASSERT_TRUE(draw(false));
    EXPECT_EQ(stats.reprojected,0);
}

TEST(FreeView, ConcurrentVehicleMatchesSerialIncludingOcclusionAndShadow) {
    Render3DConfig view;
    view.width=240; view.height=140; view.fov_deg=46; view.max_distance=100;
    view.view_pos={-6,0,3}; view.view_target={0,0,-1};
    core::TemporalOccupancyPacket pose{};
    VehicleAsset asset;
    VehicleAsset::Part part{};
    part.vertices={{-2,-1,0},{-2,1,0},{-2,0,2}};
    part.normals.assign(3,cv::Vec3f(-1,0,0));
    part.triangles={{0,1,2}};
    part.base={.2f,.6f,.9f};
    part.roughness=.5f;
    asset.parts.push_back(part);
    auto layer=prepareVehicle(view,pose,1.84f,asset,{});
    ASSERT_GT(cv::countNonZero(layer.z<100),20);
    cv::Mat1f z(view.height,view.width,1.e30f);
    z.colRange(115,125).setTo(2.f);
    auto other=z.clone();
    cv::Mat a(z.size(),CV_8UC3,cv::Scalar(75,80,110)),b=a.clone();
    composite(view,pose,nullptr,true,{},a,z,nullptr,Layers::Off,{},nullptr,-1,nullptr,&asset);
    composite(view,pose,nullptr,true,{},b,other,nullptr,Layers::Off,{},nullptr,-1,nullptr,
              &asset,{},nullptr,true,true,&layer);
    EXPECT_EQ(cv::norm(a,b,cv::NORM_INF),0);
    EXPECT_EQ(cv::norm(z,other,cv::NORM_INF),0);
    EXPECT_EQ(other(65,120),2.f);
}

TEST(FreeView, EgoLightingAntialiasesOnlyVisibleVehicleSamples) {
    if(!cudaAvailable()) GTEST_SKIP();
    auto device=makeVehicleDevice();
    Render3DConfig view;
    view.width=241; view.height=141; view.fov_deg=46; view.max_distance=100;
    view.view_pos={-6,0,3}; view.view_target={0,0,-1};
    core::TemporalOccupancyPacket pose{};
    VehicleAsset asset;
    VehicleAsset::Part part{};
    part.vertices={{-2,-1,0},{-2,1,0},{-2,0,2}};
    part.normals.assign(3,cv::Vec3f(-1,0,0));
    part.triangles={{0,1,2}};
    part.base={.25f,.32f,.38f};
    part.roughness=.17f;
    part.metallic=.55f;
    asset.parts.push_back(part);
    CameraSurfaces s;
    s.sky.emplace_back();
    s.sky[0].rays={-16,4,0,-16,0,4,-1,0,0};
    s.pixels.emplace_back(32,32,cv::Vec3b(240,30,30));
    const auto blue=prepareVehicle(view,pose,1.84f,asset,{},1,&s,device.get());
    s.pixels.front().setTo(cv::Scalar(30,30,240));
    const auto red=prepareVehicle(view,pose,1.84f,asset,{},1,&s,device.get());
    ASSERT_FALSE(blue.coverage.empty());
    EXPECT_LT(blue.coverage.total(),size_t(view.width*view.height));
    EXPECT_GT(cv::countNonZero((blue.coverage>0)&(blue.coverage<VehicleDevice::samples)),10);
    EXPECT_EQ(cv::norm(blue.z,red.z,cv::NORM_INF),0);
    EXPECT_EQ(cv::norm(blue.coverage,red.coverage,cv::NORM_INF),0);
    const auto center=cv::Point(120,97)-blue.origin;
    ASSERT_TRUE(cv::Rect(cv::Point(),blue.coverage.size()).contains(center));
    ASSERT_EQ(blue.coverage(center),VehicleDevice::samples);
    EXPECT_GT(blue.color(center)[0],red.color(center)[0]+10);
    EXPECT_LT(blue.color(center)[2],red.color(center)[2]-10);
    cv::Mat1f z(view.height,view.width,1.e30f);
    z.colRange(115,125).setTo(2.f);
    cv::Mat3b image(z.size(),cv::Vec3b(75,80,110));
    composite(view,pose,nullptr,true,{},image,z,nullptr,Layers::Off,{},nullptr,-1,nullptr,
              &asset,{},nullptr,true,true,&blue);
    EXPECT_EQ(z(97,120),2.f);
    EXPECT_EQ(image(97,120),cv::Vec3b(75,80,110));
    EXPECT_LT(z(97,110),10.f);
}

TEST(FreeView, CalibratedSweepRequiresTextureVisibilityAndWeakSourceDepth) {
    DepthView src,dst;
    auto init=[](DepthView& d,float inv) {
        d.inv=cv::Mat1f(16,32,inv);
        d.trust=cv::Mat1f(16,32,0.f);
        d.blocked=cv::Mat1b(16,32,uchar(0));
        d.live=cv::Mat1b(16,32,uchar(0));
        d.rgb=cv::Mat3b(16,32,cv::Vec3b::all(60));
    };
    init(src,.1f);
    init(dst,.105f);
    float residual=0,confidence=0;
    auto match=[&]() {
        // The true feature lies twelve cells to the right. The prior
        // projects one cell short and needs two inverse-depth steps.
        return photoMatch(src,dst,8,8,{33.5f,33.5f,1},{48.f/.109f,0,0},
                          cv::Matx33f::eye(),residual,confidence);
    };
    EXPECT_FALSE(match());
    src.rgb(8,8)=dst.rgb(8,20)=cv::Vec3b::all(185);
    src.rgb(8,7)=dst.rgb(8,19)=cv::Vec3b::all(35);
    ASSERT_TRUE(match());
    EXPECT_NEAR(residual,.009f,.0001f);
    EXPECT_GT(confidence,.6f);
    dst.blocked(8,20)=255;
    EXPECT_FALSE(match());
    dst.blocked(8,20)=0;
    src.trust(8,8)=1;
    EXPECT_FALSE(match());
    src.trust(8,8)=0;
    dst.live.setTo(255);
    dst.inv.setTo(.25f);
    EXPECT_FALSE(match());
}

TEST(FreeView, EgoLightingUsesAllCamerasAndResetsAfterSeek) {
    ViewHistory history;
    CameraSurfaces s;
    s.width=s.height=2;
    s.version=59;
    s.grids.resize(6,Surface(4));
    for (int k=0;k<6;++k) s.pixels.emplace_back(8,8,cv::Vec3b::all(k?20:245));
    core::EgoPosePacket pose{};
    pose.valid=true;
    std::vector<core::CameraColorObservation> cams(6);
    for (auto& c:cams) c.projection={1,0,0,0,0,1,0,0,0,0,1,0};
    auto advance=[&] {
        ++pose.frame_id;
        pose.timestamp_ns+=100000000;
        history.update(s,pose,cams);
    };
    advance();
    EXPECT_NEAR(s.ego_light,.25f,.001f);
    for (auto& p:s.pixels) p.setTo(cv::Scalar::all(110));
    advance();
    EXPECT_GT(s.ego_light,.25f);
    EXPECT_LT(s.ego_light,.5f);
    pose.reset_map=true;
    advance();
    EXPECT_EQ(s.ego_light,1.f);
}
} // namespace
} // namespace lidar_core::nodes::view
