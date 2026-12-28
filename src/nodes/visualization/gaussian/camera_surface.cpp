#include "camera_surface.h"
#include "anchor_surface.h"
#include "joint_depth.h"
#include "observed_depth.h"
#include "3rd_party/log_mgr/log_mgr.h"
#include <opencv2/imgproc.hpp>
#include <algorithm>

namespace lidar_core::nodes::view {
std::vector<const TextureFrame*> CameraSurfaces::select(cv::Vec3f eye,cv::Vec3f forward) const {
    std::vector<std::pair<float,const TextureFrame*>> matches;
    for (const auto& frame:candidates) {
        const float cosine=forward.dot(frame->forward);
        const auto delta=frame->eye-eye;
        if (cosine<.45f || delta.dot(delta)>100) continue;
        const float distance=delta.dot(delta)+24*(1-cosine);
        matches.emplace_back(distance,frame.get());
    }
    std::sort(matches.begin(),matches.end(),[](auto& a,auto& b){ return a.first<b.first; });
    std::vector<const TextureFrame*> result;
    for (const auto& item:matches) {
        if (!result.empty() && cv::norm(item.second->eye-result.front()->eye)<.65 &&
            item.second->forward.dot(result.front()->forward)>.94f) continue;
        result.push_back(item.second);
        if (result.size()==2) break;
    }
    return result;
}

// Project synchronized fused semantic voxels onto the depth grid. Keep geometric
// labels for unknown voxels and avoid assigning sky to distant physical obstacles.
std::array<size_t,11> CameraSurfaces::segment(const core::OccupancyPacket& occ,
        const core::Transform4f& t,const std::vector<core::CameraColorObservation>& cams) {
    std::array<size_t,11> counts{};
    if (!occ.gridValid() || occ.classes.size()!=occ.cellCount() || grids.size()!=cams.size()) return counts;
    using S=SurfaceVertex;
    const cv::Matx33f inv(t[0],t[4],t[8],t[1],t[5],t[9],t[2],t[6],t[10]);
    const cv::Vec3f center(t[3],t[7],t[11]),origin(occ.origin_x,occ.origin_y,occ.origin_z);
    const float scale=1/occ.voxel_size;
    sky.resize(grids.size());
    std::vector<std::array<size_t,11>> sums(grids.size());
    cameraBatch(int(grids.size()),true,[&](cv::Range range) {
      for (int k=range.start;k<range.end;++k) {
        const cv::Matx34f proj(cams[k].projection.data());
        auto& view=sky[k];
        view.rays=proj.get_minor<3,3>(0,0)*inv;
        view.eye=center-view.rays.inv()*cv::Vec3f(proj(0,3),proj(1,3),proj(2,3));
        view.mask=cv::Mat1b(height,width,uchar(0));
        for (int y=0;y<height;++y) for (int x=0;x<width;++x) {
            auto& v=grids[k][y*width+x];
            const auto p=inv*(v.world-center);
            const auto a=(p-origin)*scale;
            int label=0;
            if (v.camera_z>0 && a[0]>=0 && a[0]<occ.width && a[1]>=0 && a[1]<occ.height &&
                a[2]>=0 && a[2]<occ.depth)
                label=occ.classes[occ.cellIndex(int(a[0]),int(a[1]),int(a[2]))];
            if (label>=1 && label<=8) v.kind=S::Traffic;
            else if (label==15) v.kind=S::Foliage;
            else if (label==16 || label==18 || label==19) v.kind=S::Thin;
            else if (label==13 || label==14) v.kind=S::Structure;
            else if (label==11 || label==12 || label==17) v.kind=S::Curb;
            else if ((label==9 || label==10) &&
                std::abs(p[2]-plane.dot(cv::Vec3f(p[0],p[1],1)))<.18f) v.kind=S::Ground;
            else if (!label && !pixels.empty() && y<height*.43f && (v.camera_z==0 || v.camera_z>35)) {
                const auto c=pixels[k](4*y+1,4*x+1);
                if (c[0]>153 && c[1]>135 && c[0]+9>=c[2] && c[1]<c[0]+10) view.mask(y,x)=255;
            }
        }
        // Retain bright sky regions connected to the top edge only.
        for (int x=0;x<width;++x) if (view.mask(0,x)==255)
            cv::floodFill(view.mask,{x,0},cv::Scalar(128));
        cv::compare(view.mask,128,view.mask,cv::CMP_EQ);
        for (int i=0;i<width*height;++i) {
            auto& v=grids[k][i];
            if (view.mask.data[i]) { v.kind=S::Sky; v.camera_z=0; }
            ++sums[k][v.kind];
        }
      }
    });
    for (const auto& sum:sums) for (size_t j=0;j<sum.size();++j) counts[j]+=sum[j];
    return counts;
}

void CameraSurfaces::setOccluders(const core::Transform4f& pose,
                                  const std::vector<core::Detection>& boxes) {
    occluders.clear();
    for (const auto& b : boxes) {
        if (b.track_id < 0 || !(b.w > 0 && b.l > 0 && b.h > 0) ||
            !std::isfinite(b.x+b.y+b.z+b.w+b.l+b.h+b.rt)) continue;
        const float c = std::cos(b.rt), s = std::sin(b.rt);
        auto& object = occluders.emplace_back();
        object.box = b;
        auto& corners = object.corners;
        for (int i = 0; i < 8; ++i) {
            const float dx = (i&1 ? .5f : -.5f)*b.w, dy = (i&2 ? .5f : -.5f)*b.l;
            auto& p = corners[i];
            core::transformPoint(pose, b.x+c*dx-s*dy, b.y+s*dx+c*dy, b.z+(i&4 ? .5f : -.5f)*b.h,
                                 p[0],p[1],p[2]);
        }
    }
}


namespace {

// Fit z = ax + by + c near the wheel tracks. Suppress curbs and obstacles.
cv::Vec3f roadPlane(const std::vector<core::PointXYZI>& cloud, float height) {
    cv::Vec3f plane(0,0,-height);
    for (float tolerance : {.36f,.14f,.08f}) {
        cv::Matx33f normal = cv::Matx33f::zeros();
        cv::Vec3f rhs(0,0,0);
        for (const auto& p:cloud) {
            const cv::Vec3f v(p.x,p.y,1);
            if (!(std::abs(p.x)<14 && std::abs(p.y)<3 &&
                  std::abs(v.dot(plane)-p.z)<tolerance)) continue;
            normal += v*v.t();
            rhs += v*p.z;
        }
        cv::Vec3f fit;
        if (normal(2,2)<64 || !cv::solve(normal,rhs,fit,cv::DECOMP_CHOLESKY) ||
            std::abs(fit[2]+height)>.3f || std::hypot(fit[0],fit[1])>.12f) break;
        plane=fit;
    }
    return plane;
}

// Without monocular depth, interpolate inverse Z between nearby LiDAR rings.
// Do not bridge a large depth step between foreground and background.
cv::Mat1f lidarDepth(const core::CameraColorObservation& cam,
                     const std::vector<core::PointXYZI>& cloud, cv::Size size, float height) {
    cv::Mat1f inv(size,0.f);
    for (const auto& p:cloud) {
        if (isVehicleReturn(p.x,p.y,p.z,height)) continue;
        float u,v,z;
        if (!core::projectLidarPoint(cam.projection,p.x,p.y,p.z,u,v,z) ||
            !(z>1.5f && u>=0 && v>=0 && u<size.width*4 && v<size.height*4)) continue;
        auto& sample=inv(int(v/4),int(u/4));
        sample=std::max(sample,1/z);
    }
    auto bridge=[](float* row,int n,int step,int gap) {
        int last=-1;
        for (int i=0;i<n;++i) {
            const float b=row[i*step];
            if (!b) continue;
            if (last>=0 && i-last<=gap) {
                const float a=row[last*step];
                if (std::abs(a-b)<.25f*std::max(a,b))
                    for (int k=last+1;k<i;++k) row[k*step]=a+(b-a)*(k-last)/(i-last);
            }
            last=i;
        }
    };
    for (int y=0;y<inv.rows;++y) bridge(inv.ptr<float>(y),inv.cols,1,10);
    for (int x=0;x<inv.cols;++x) bridge(inv.ptr<float>()+x,inv.rows,inv.cols,18);
    cv::medianBlur(inv,inv,5);
    return inv;
}
// A guide-aware correction on the texture grid, independent of planning depth.
// Reject a return at the wrong depth even if its colour matches.
void refineEdges(cv::Mat1f& inv,const cv::Mat1f& anchors,const cv::Mat3b& rgb) {
    const int w=inv.cols;
    for (int y=1;y<inv.rows-1;++y) for (int x=1;x<w-1;++x) {
        float& d=inv(y,x);
        if (!(d>.026f)) continue;
        float sum=0, weight=0;
        const auto c=rgb(y,x);
        for (int j=y-1;j<=y+1;++j) for (int i=x-1;i<=x+1;++i) {
            const float z=anchors(j,i);
            if (z<=0 || std::abs(z*d-1)>.09f) continue;
            const auto b=rgb(j,i);
            const int delta=std::abs(c[0]-b[0])+std::abs(c[1]-b[1])+std::abs(c[2]-b[2]);
            if (delta>90) continue;
            const float k=(i==x && j==y ? 4.f : 1.f)/(1.f+.002f*delta*delta);
            sum+=k/z; weight+=k;
        }
        if (weight>0) d=(d*1.5f+sum)/(1.5f+weight);
    }
}
// Source-camera inverse depth corrected by sparse residuals. Accumulate into a
// separate buffer so no estimated sample can become a new measurement.
using DepthStats=CameraSurfaces::DepthStats;
int rgbDistance(const cv::Vec3b& a,const cv::Vec3b& b) {
    return std::abs(a[0]-b[0])+std::abs(a[1]-b[1])+std::abs(a[2]-b[2]);
}
void guideDepth(cv::Mat1f& inv,const cv::Mat1f& anchors,const cv::Mat1b& live,
                const cv::Mat3b& rgb,cv::Mat1f& trust,DepthStats& stats) {
    const int w=inv.cols,h=inv.rows;
    trust=cv::Mat1f(inv.size(),0.f);
    cv::Mat1f residual(inv.size(),0.f);
    for (int y=0;y<h;++y) for (int x=0;x<w;++x) {
        const float z=anchors(y,x);
        if (!(z>0)) continue;
        const bool fresh=live(y,x)!=0;
        const float d=inv(y,x);
        // Never promote history into a new occluded region. A large error at
        // a live return can also indicate subpixel foreground/background mixing.
        if (!(d>0) || std::abs(d*z-1)>(fresh ? .16f:.045f)) continue;
        if (fresh) ++stats.live;
        else ++stats.temporal;
        const float delta=1/z-d;
        const auto c=rgb(y,x);
        for (int j=std::max(0,y-1);j<=std::min(h-1,y+1);++j)
            for (int i=std::max(0,x-1);i<=std::min(w-1,x+1);++i) {
                const int r=(i-x)*(i-x)+(j-y)*(j-y);
                const float q=inv(j,i);
                if (!(q>0) || std::abs(q-d)>.045f*d || (r && live(j,i))) continue;
                const int dc=rgbDistance(c,rgb(j,i));
                if (dc>78) continue;
                const float weight=(fresh ? 1.f:.19f)*(r ? .75f/r:4.f)/
                                   (1.f+.0015f*dc*dc);
                residual(j,i)+=delta*weight;
                trust(j,i)+=weight;
            }
    }
    for (int y=0;y<h;++y) for (int x=0;x<w;++x) {
        float& d=inv(y,x);
        if (d>0) {
            // Mono depth keeps unit weight. A direct hit carries more weight
            // than a nearby residual or a reprojected historical return.
            d+=residual(y,x)/(1.f+trust(y,x));
            continue;
        }
        if (live(y,x)) {
            d=1/anchors(y,x);
            trust(y,x)=4.f;
            ++stats.live;
        } else {
            // Only bridge a hole bracketed by two live, same-surface samples.
            // Never follow another filled pixel across the silhouette.
            for (int axis=0;axis<2 && !d;++axis) {
                const int dx=axis==0,dy=axis==1;
                float ends[2]={};
                int steps[2]={};
                for (int side=0;side<2;++side) {
                    const int sign=side ? 1:-1;
                    for (int k=1;k<=3;++k) {
                        const int i=x+sign*k*dx,j=y+sign*k*dy;
                        if (i<0 || j<0 || i>=w || j>=h ||
                            rgbDistance(rgb(y,x),rgb(j,i))>60) break;
                        if (!live(j,i)) continue;
                        ends[side]=anchors(j,i);
                        steps[side]=k;
                        break;
                    }
                }
                if (ends[0]>0 && ends[1]>0 &&
                    std::abs(ends[0]-ends[1])<.055f*std::min(ends[0],ends[1])) {
                    d=(steps[0]/ends[1]+steps[1]/ends[0])/(steps[0]+steps[1]);
                    trust(y,x)=1.f;
                }
            }
        }
        if (d>0) ++stats.filled;
    }
}

// Project source rays into an immutable aligned depth layer. Source and target
// optical Z are generally different. Solve Zt = ray.z * Zs + offset.z before
// comparing or fusing values, even when the camera baselines are nonzero.
void crossCheck(cv::Mat1f& inv,const cv::Mat3b& rgb,const cv::Mat1f& trust,
                const cv::Matx33f& inverse,const cv::Vec3f& origin,
                const std::vector<core::CameraColorObservation>& cams,size_t index,
                const cv::Mat& depth_cm,DepthStats& stats) {
    const int w=inv.cols,h=inv.rows;
    for (size_t k=0;k<cams.size();++k) {
        const auto& other=cams[k];
        if (k==index || !other.rgb || other.width/4!=w || other.height/4!=h) continue;
        const cv::Matx34f p(other.projection.data());
        const auto m=p.get_minor<3,3>(0,0);
        const auto a=m*inverse;
        const auto t=m*origin+cv::Vec3f(p(0,3),p(1,3),p(2,3));
        // Cull camera pairs separated by any target frustum plane.
        int reject=31;
        for (float z:{2.f,45.f}) for (int y:{0,h-1}) for (int x:{0,w-1}) {
            const auto q=(a*cv::Vec3f(4*x+1.5f,4*y+1.5f,1))*z+t;
            reject &= (q[2]<1 ? 1:0)|(q[0]<0 ? 2:0)|(q[1]<0 ? 4:0)|
                      (q[0]>=4*w*q[2] ? 8:0)|(q[1]>=4*h*q[2] ? 16:0);
        }
        if (reject) continue;
        const cv::Mat1w layer=depth_cm.rowRange(k*h,(k+1)*h);
        for (int y=0;y<h;++y) {
            const auto base=a*cv::Vec3f(1.5f,4*y+1.5f,1);
            const auto step=a*cv::Vec3f(4,0,0);
            for (int x=0;x<w;++x) {
                float& d=inv(y,x);
                if (!(d>1/45.f && d<.5f) || trust(y,x)>=4) continue;
                const auto ray=base+step*float(x);
                if (ray[2]<.3f) continue;
                const auto q=ray+t*d;
                if (!(q[2]>d && q[0]>=0 && q[1]>=0 && q[0]<4*w*q[2] && q[1]<4*h*q[2])) continue;
                const int u=int(q[0]/q[2]),v=int(q[1]/q[2]);
                if (u>=4*w || v>=4*h) continue;
                const float z=.01f*layer(v/4,u/4);
                if (!(z>1)) continue;
                const float error=std::abs(z*d-q[2]);
                const float limit=.045f*q[2]+.06f*d;
                const auto* pixel=other.rgb+3*(v*other.width+u);
                const int dc=rgbDistance(rgb(y,x),cv::Vec3b(pixel[0],pixel[1],pixel[2]));
                // Reject occlusions, disocclusions and unmatched colours.
                if (error>=limit || dc>90 || z-t[2]<=0) { ++stats.rejected; continue; }
                const float measured=ray[2]/(z-t[2]);
                if (std::abs(measured-d)>.06f*d) { ++stats.rejected; continue; }
                const float wgt=.6f*(1-error/limit)/(1+trust(y,x)+.0006f*dc*dc);
                d+=(measured-d)*(wgt/(1+wgt));
                ++stats.cross_view;
            }
        }
    }
}
} // namespace

CameraSurfaces buildSurfaces(const std::vector<core::CameraColorObservation>& cameras,
        const std::vector<core::PointXYZI>& cloud, const core::Transform4f& pose,
        const cv::Mat& depth_cm, float sensor_height, bool reality,int version,
        const std::vector<core::PointXYZI>& prior,const std::vector<core::Detection>& boxes) {
    if (cameras.empty()) return {};
    const int w=cameras.front().width/4,h=cameras.front().height/4;
    if (w<2 || h<2) return {};
    CameraSurfaces out;
    out.width=w; out.height=h; out.reality=reality; out.layered=version>=12; out.version=version;
    const auto plane=roadPlane(cloud,sensor_height);
    out.plane=plane;
    const cv::Vec3f normal(-plane[0],-plane[1],1);
    const bool dense=depth_cm.type()==CV_16UC1 && depth_cm.cols==w &&
                     size_t(depth_cm.rows)==h*cameras.size();
    // Each camera writes one preallocated slot. Preserve manifest order,
    // including when a camera fails calibration and is skipped.
    out.grids.resize(cameras.size());
    if (version>=23) out.pixels.resize(cameras.size());
    std::vector<DepthStats> stats(cameras.size());
    std::vector<size_t> corrected(cameras.size()),matches(cameras.size());
    const bool joint=version>=42 && dense && cameras.size()>1;
    std::vector<DepthView> layers(joint?cameras.size():0);
    auto emitGrid = [&](size_t i,const cv::Mat1f& inv,const cv::Mat1f& anchors,
                        const cv::Mat& reduced,const cv::Matx33f& inverse,const cv::Vec3f& origin,
                        const cv::Mat1f& trust) {
        auto& grid=out.grids[i];
        grid.resize(size_t(w)*h);
        for (int y=0;y<h;++y) for (int x=0;x<w;++x) {
            const auto ray=inverse*cv::Vec3f(4*x+1.5f,4*y+1.5f,1);
            const float slope=ray.dot(normal);
            const float ground=slope<-.01f ? (plane[2]-origin.dot(normal))/slope : 0.f;
            float z=inv(y,x)>0 ? 1/inv(y,x) : 0;
            // Regularize the road where estimated depth agrees with the ground.
            const bool nearRoad=ground>1 && ground<32 && (!z || z>.87f*ground);
            const bool blocked=version>=11 && anchors(y,x)>0 && anchors(y,x)<ground*.92f &&
                (version<41 || z<ground*.96f);
            // Stabilize metric paint and asphalt on the fitted road. Keep
            // direct hits and any measured curb above the road untouched.
            const bool pavement=version>=56 && dense && trust(y,x)<7.f &&
                std::abs((z-ground)*slope)<.115f && (!anchors(y,x) ||
                std::abs((anchors(y,x)-ground)*slope)<.115f);
            const bool road=nearRoad && !blocked && (version<52 || !dense || trust(y,x)<.55f || pavement) &&
                (version<11 || !z || z<ground*1.18f || ground<9);
            if (road) z=ground;
            if (!reality && !z && y<h/2) z=65;
            // Compress remote depth beyond the map to limit sky/horizon tearing.
            if (z>35.f) z=35.f+25.f*(1.f-std::exp((35.f-z)/25.f));
            if (!(z>1 && z<=100)) continue;
            const auto local=origin+ray*z;
            auto& vertex=grid[y*w+x];
            auto& world=vertex.world;
            core::transformPoint(pose,local[0],local[1],local[2],world[0],world[1],world[2]);
            vertex.camera_z=z;
            if (out.layered)
                vertex.kind=road ? SurfaceVertex::Ground :
                    z>35 ? SurfaceVertex::Distant : SurfaceVertex::Smooth;
            const auto color=reduced.at<cv::Vec3b>(y,x);
            vertex.bgr={color[2],color[1],color[0]};
        }
        if (out.layered) {
            for (int y=1;y<h-1;++y) for (int x=1;x<w-1;++x) {
                const int j=y*w+x;
                auto& v=grid[j];
                if (v.kind!=SurfaceVertex::Smooth) continue;
                const auto discontinuity=[&](int step) {
                    const float a=grid[j-step].camera_z,b=grid[j+step].camera_z;
                    return std::abs(a+b-2*v.camera_z)>.12f+.033f*v.camera_z;
                };
                if (discontinuity(1) || discontinuity(w)) v.kind=SurfaceVertex::Discontinuity;
            }
        }
    };
    auto buildCamera = [&](size_t i) {
        const auto& cam=cameras[i];
        if (!cam.rgb || cam.width/4!=w || cam.height/4!=h) return;
        const cv::Matx34f p(cam.projection.data());
        cv::Matx33f inverse;
        if (!cv::invert(p.get_minor<3,3>(0,0),inverse)) return;
        const cv::Vec3f origin=-(inverse*cv::Vec3f(p(0,3),p(1,3),p(2,3)));
        cv::Mat1f inv;
        if (dense && cv::countNonZero(depth_cm.rowRange(i*h,(i+1)*h))) {
            auto layer=depth_cm.rowRange(i*h,(i+1)*h);
            cv::divide(100.,layer,inv,CV_32F);
            inv.setTo(0,layer==0);
        } else inv=lidarDepth(cam,cloud,{w,h},sensor_height);
        cv::Mat rgb(cam.height,cam.width,CV_8UC3,const_cast<uint8_t*>(cam.rgb)), reduced;
        const cv::Mat crop=rgb(cv::Rect(0,0,w*4,h*4));
        if (version>=23) cv::cvtColor(crop,out.pixels[i],cv::COLOR_RGB2BGR);
        cv::resize(crop,reduced,{w,h},0,0,cv::INTER_AREA);
        cv::Mat1f anchors,trust;
        cv::Mat1b live,blocked;
        if (version>=11) {
            // Direct z-buffered LiDAR samples. Do not smooth across an image edge.
            anchors=cv::Mat1f(h,w,0.f);
            for (const auto& q:cloud) {
                float u,v,z;
                if (isVehicleReturn(q.x,q.y,q.z,sensor_height) ||
                    !core::projectLidarPoint(cam.projection,q.x,q.y,q.z,u,v,z) ||
                    !(z>1.5f && z<(version>=32 ? 64:38) && u>=0 && u<4*w && v>=0 && v<4*h)) continue;
                auto& a=anchors(int(v)/4,int(u)/4);
                if (!a || z<a) a=z;
            }
            if (version>=32) cv::compare(anchors,0,live,cv::CMP_GT);
            if (version>=52 && dense) {
                blocked=motionHull(cam,boxes,inv.size());
                // ScanWindow is newest first. Preserve fresh returns over
                // stale ones and never replace the current z-buffer.
                for (const auto& q:prior) {
                    float u,v,z;
                    if (!core::projectLidarPoint(cam.projection,q.x,q.y,q.z,u,v,z) ||
                        !(z>1.5f && z<64 && u>=0 && v>=0 && u<4*w && v<4*h)) continue;
                    const int x=int(u)/4,y=int(v)/4;
                    if (!anchors(y,x) && !blocked(y,x)) anchors(y,x)=z;
                }
            } else if (!prior.empty()) {
                cv::Mat1f past(h,w,0.f);
                for (const auto& q:prior) {
                    float u,v,z;
                    if (!core::projectLidarPoint(cam.projection,q.x,q.y,q.z,u,v,z) ||
                        !(z>2 && z<64 && u>=0 && v>=0 && u<4*w && v<4*h)) continue;
                    const int x=int(u)/4,y=int(v)/4;
                    const float gate=version>=41?.21f:version>=32?.045f:.06f;
                    if (anchors(y,x)>0 || (version>=32 && !(inv(y,x)>0)) ||
                        (inv(y,x)>0 && std::abs(z*inv(y,x)-1)>gate)) continue;
                    auto& old=past(y,x);
                    if (!old || z<old) old=z;
                }
                for (int y=0;y<h;++y) for (int x=0;x<w;++x) if (past(y,x)>0) {
                    anchors(y,x)=past(y,x);
                    if (!inv(y,x)) inv(y,x)=1/past(y,x);
                }
            }
            if (version>=52 && dense) {
                corrected[i]=observedDepth(inv,anchors,live,reduced,blocked,trust,stats[i],version>=58);
            } else if (version>=32) {
                guideDepth(inv,anchors,live,reduced,trust,stats[i]);
                if (dense && !joint) crossCheck(inv,reduced,trust,inverse,origin,cameras,i,depth_cm,stats[i]);
                if (version>=41 && dense)
                    corrected[i]=anchorSurface(inv,anchors,live,reduced);
            } else refineEdges(inv,anchors,reduced);
        }
        if (joint) {
            layers[i]={inv,anchors,trust,live,reduced,inverse,p.get_minor<3,3>(0,0),origin,blocked};
        } else {
            emitGrid(i,inv,anchors,reduced,inverse,origin,trust);
        }
    };
    cameraBatch(int(cameras.size()),version>=21, [&](const cv::Range& r) {
        for (int i=r.start;i<r.end;++i) buildCamera(i);
    });
    // Use the completed, LiDAR-corrected layers as a single immutable
    // batch. Each camera writes only its own grid and statistics.
    if (joint) cameraBatch(int(cameras.size()),true,[&](const cv::Range& r) {
        for (int i=r.start;i<r.end;++i) {
            const auto& src=layers[i];
            if (src.inv.empty()) continue;
            const auto inv=jointDepth(layers,i,stats[i],version>=53,&matches[i]);
            emitGrid(i,inv,src.anchors,src.rgb,src.rays,src.eye,src.trust);
        }
    });
    if (version>=53) {
        size_t total=0;
        for (auto n:matches) total+=n;
        LOG_INFO_FMT("[Stereo] matches={}",total);
    }
    if (version>=41) {
        size_t total=0;
        for (auto n:corrected) total+=n;
        LOG_INFO_FMT("[AnchorSurface] supported={}",total);
    }
    for (const auto& item:stats) {
        out.depth_stats.live+=item.live;
        out.depth_stats.temporal+=item.temporal;
        out.depth_stats.filled+=item.filled;
        out.depth_stats.cross_view+=item.cross_view;
        out.depth_stats.rejected+=item.rejected;
    }
    if (version>=23 && std::any_of(out.grids.begin(),out.grids.end(),[](auto& g){return g.empty();})) out.pixels.clear();
    out.grids.erase(std::remove_if(out.grids.begin(),out.grids.end(),
                                   [](const auto& grid){ return grid.empty(); }),out.grids.end());
    return out;
}

void BackgroundMemory::update(CameraSurfaces& out,const core::EgoPosePacket& pose,
                              const std::vector<core::Detection>& boxes) {
    out.keyframes.clear();
    out.background.clear();
    if (!pose.reset_map && pose.valid && !pose.degraded && pose.frame_id==last_.frame_id+1 &&
        last_.valid && last_.source==pose.source && pose.timestamp_ns>last_.timestamp_ns &&
        pose.timestamp_ns-last_.timestamp_ns<=750000000)
    {
        if (!out.reality) out.background=std::move(previous_);
    }
    else history_.clear();
    if (!out.reality) history_.clear();
    previous_.clear();
    last_=pose;
    if (!pose.valid || pose.degraded) return;

    const auto& t=pose.transform;
    struct Mask { float x,y,z,c,s,w,l,h; };
    std::vector<Mask> masks;
    for (const auto& b:boxes)
        masks.push_back({b.x,b.y,b.z,std::cos(b.rt),std::sin(b.rt),
                         b.w*.5f+.4f,b.l*.5f+.4f,b.h*.5f+.4f});
    auto tracked=[&](const SurfaceVertex& v) {
        const auto q=v.world-cv::Vec3f(t[3],t[7],t[11]);
        const float u=t[0]*q[0]+t[4]*q[1]+t[8]*q[2];
        const float w=t[1]*q[0]+t[5]*q[1]+t[9]*q[2];
        const float z=t[2]*q[0]+t[6]*q[1]+t[10]*q[2];
        for (const auto& b:masks) {
            const float x=u-b.x,y=w-b.y;
            if (std::abs(z-b.z)<b.h && std::abs(b.c*x+b.s*y)<b.w &&
                std::abs(b.c*y-b.s*x)<b.l) return true;
        }
        return false;
    };
    // Three previous frames, capped both by age and sample count. The current
    // track mask is tested in the compositor, after projection into the new view.
    while (!history_.empty() && pose.timestamp_ns-history_.front().first>450000000)
        history_.pop_front();
    for (auto i=history_.rbegin();i!=history_.rend();++i) out.keyframes.push_back(i->second);
    auto& bg=out.background;
    bg.erase(std::remove_if(bg.begin(),bg.end(),tracked),bg.end());
    const int w=out.width,h=out.height;
    previous_.reserve(size_t(w)*h*out.grids.size()/9);
    for (const auto& grid:out.grids) {
        for (int y=1;y<h-1;y+=3) for (int x=1;x<w-1;x+=3) {
            const int i=y*w+x;
            const auto& v=grid[i];
            if (v.kind==SurfaceVertex::Traffic || !(v.camera_z>2 && v.camera_z<35)) continue;
            auto close=[&](int j){return std::abs(grid[j].camera_z-v.camera_z)<.035f*v.camera_z;};
            if (close(i-1) && close(i+1) && close(i-w) && close(i+w) && !tracked(v))
                previous_.push_back(v);
        }
    }
    if (out.reality && !previous_.empty()) {
        // Keep a fixed budget even if the input image size grows.
        if (previous_.size()>65000) {
            const size_t n=previous_.size();
            for (size_t j=0;j<65000;++j) previous_[j]=previous_[j*n/65000];
            previous_.resize(65000);
        }
        history_.emplace_back(pose.timestamp_ns,std::make_shared<Surface>(std::move(previous_)));
        while (history_.size()>3) history_.pop_front();
    }
}

// Sample a local road texture in metres. Blend camera borders and reuse earlier
// observations in the blind spot, with a per-texel age limit.
void RoadMemory::update(CameraSurfaces& out,const core::Transform4f& pose,
                        const std::vector<core::CameraColorObservation>& cameras,
                        uint64_t frame,int history) {
    constexpr float step=.03f;
    constexpr int w=734,h=334;
    if (out.grids.empty() || out.grids.size()!=cameras.size()) return;
    const auto& plane=out.plane;
    const cv::Matx44f t(pose.data());
    const cv::Matx43f local(step,0,-8, 0,step,-5,
        plane[0]*step,plane[1]*step,plane[2]-8*plane[0]-5*plane[1], 0,0,1);
    const auto world=t*local;
    cv::Mat4f sums(h,w,cv::Vec4f::all(0));
    // Split by output row so overlapping cameras still accumulate in
    // the same order without locks or floating-point reductions.
    cv::parallel_for_(cv::Range(0,h), [&](const cv::Range& rows) {
        for (size_t k=0;k<cameras.size();++k) {
            const auto& grid=out.grids[k];
            const auto homography=cv::Matx34f(cameras[k].projection.data())*local;
            for (int y=rows.start;y<rows.end;++y) for (int x=0;x<w;++x) {
                const auto p=homography*cv::Vec3f(x,y,1);
                if (p[2]<1) continue;
                const float u=p[0]/(4*p[2]),v=p[1]/(4*p[2]);
                if (!(u>=0 && u<out.width && v>=0 && v<out.height)) continue;
                const auto& s=grid[int(v)*out.width+int(u)];
                if (std::abs(s.camera_z-p[2])>.025f*p[2]) continue;
                const float edge=std::min({u,out.width-u,v,out.height-v});
                const float weight=std::min(edge/45.f,1.f);
                const auto& cam=cameras[k];
                const auto* rgb=cam.rgb+3*(int(v*4)*cam.width+int(u*4));
                sums(y,x)+=cv::Vec4f(rgb[2],rgb[1],rgb[0],1)*weight;
            }
        }
    }, 4);
    cv::Mat4f cache(h,w,cv::Vec4f::all(0));
    if (!previous_.empty() && frame>last_ && frame-last_<uint64_t(history)) {
        const auto warp=from_world_*world;
        cv::warpPerspective(previous_,cache,warp,{w,h},cv::INTER_NEAREST|cv::WARP_INVERSE_MAP);
    }
    from_world_=cv::Matx34f(1/step,0,0,8/step, 0,1/step,0,5/step, 0,0,0,1)*t.inv();
    out.road.create(h,w);
    out.road_to_world=world;
    for (int i=0;i<w*h;++i) {
        const auto& s=sums(i);
        auto& c=cache(i);
        c[3]-=float(frame-last_);
        if (s[3]>0) {
            const float alpha=c[3]>0 ? std::min(1.f,s[3]*2) : 1.f;
            for (int j=0;j<3;++j) c[j]+=alpha*(s[j]/s[3]-c[j]);
            c[3]=history;
        }
        if (c[3]<=0) c=cv::Vec4f::all(0);
        out.road(i)={cv::saturate_cast<uchar>(c[0]),cv::saturate_cast<uchar>(c[1]),
                     cv::saturate_cast<uchar>(c[2]),uchar(c[3]>0)};
    }
    previous_=cache;
    last_=frame;
}

} // namespace lidar_core::nodes::view
