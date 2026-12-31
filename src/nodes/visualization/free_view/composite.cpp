#include "composite.h"
#include "disocclusion.h"
#include "scene_light.h"
#include "vehicle_light.h"
#include "navigation_overlay.h"
#include "raster.h"
#include "3rd_party/log_mgr/log_mgr.h"
#include <opencv2/imgproc.hpp>

namespace lidar_core::nodes::view {
float textureScore(const core::TextureKeyframe& frame, const cv::Vec3f& eye) {
    const cv::Vec3f center(frame.center.data()), source(frame.eye.data());
    const auto a = source - center, b = eye - center;
    const float norm = std::sqrt(a.dot(a) * b.dot(b));
    const float cosine = norm > .01f ? a.dot(b) / norm : 1.f;
    if (cosine < .15f) return 0;
    const auto delta = source - eye;
    return cosine * frame.quality / (1 + .0025f * delta.dot(delta));
}

namespace {
using V = cv::Vec3f;
struct Vertex {
    float x,y,z;
    V color;
    V uvz{};
};
LitVertex lit(const Vertex& v) {
    return {v.x,v.y,v.z,v.color[0],v.color[1],v.color[2]};
}

struct Lens {
    V eye, forward, right, up;
    float focal,cx,cy,far;
    explicit Lens(const Render3DConfig& view)
        : eye(view.view_pos.data()), forward(cv::normalize(V(view.view_target.data())-eye)),
          right(cv::normalize(forward.cross({0,0,1}))), up(right.cross(forward)),
          focal(.5f*view.height/std::tan(view.fov_deg*CV_PI/360)),
          cx((view.width-1)*.5f), cy((view.height-1)*.5f), far(view.max_distance) {}

    Vertex project(const V& world, const V& color) const {
        const V v=world-eye;
        const float z=v.dot(forward);
        if (!(z>.1f && z<=far)) return {};
        return {cx+v.dot(right)*focal/z,cy-v.dot(up)*focal/z,z,color};
    }
};

struct Canvas {
    cv::Mat image;
    cv::Mat1f& depth;
    cv::Mat1i* owner = nullptr;
    int index = -1;
    cv::Mat1f* quality = nullptr;
    float confidence=1.f;
    const cv::Mat3b* source=nullptr;
    void triangle(const Vertex& a,const Vertex& b,const Vertex& c) {
        if (!a.z || !b.z || !c.z) return;
        const float left=std::max(0.f,std::min({a.x,b.x,c.x}));
        const float top=std::max(0.f,std::min({a.y,b.y,c.y}));
        const float right=std::min(float(depth.cols-1),std::max({a.x,b.x,c.x}));
        const float bottom=std::min(float(depth.rows-1),std::max({a.y,b.y,c.y}));
        if (left>right || top>bottom) return;
        const float bx=b.x-a.x,by=b.y-a.y,cx=c.x-a.x,cy=c.y-a.y;
        const float det=bx*cy-by*cx;
        if (std::abs(det)<1.e-5f) return;
        for (int y=int(std::ceil(top));y<=bottom;++y) {
            auto* row=image.empty() ? nullptr : image.ptr<cv::Vec3b>(y);
            auto* front=depth.ptr<float>(y);
            for (int x=int(std::ceil(left));x<=right;++x) {
                const float u=((x-a.x)*cy-(y-a.y)*cx)/det;
                const float v=((y-a.y)*bx-(x-a.x)*by)/det;
                if (u<-.0001f || v<-.0001f || u+v>1.0001f) continue;
                const float wa=(1-u-v)/a.z,wb=u/b.z,wc=v/c.z;
                const float z=1/(wa+wb+wc);
                if (z>=front[x]) continue;
                front[x]=z;
                if (quality) (*quality)(y,x)=confidence;
                if (owner) (*owner)(y,x)=index;
                if (row && source) {
                    const V tex=a.uvz*wa+b.uvz*wb+c.uvz*wc;
                    const auto col=sampleSource(source->data,source->cols,source->rows,
                                                tex[0]/tex[2],tex[1]/tex[2]);
                    row[x]=cv::Vec3b(uchar(col),uchar(col>>8),uchar(col>>16));
                } else if (row) row[x]=(a.color*wa+b.color*wb+c.color*wc)*z;
            }
        }
    }
};

// Rasterize the nearest box faces into a separate visibility buffer. Never
// use these approximate surfaces as measured depth or as camera texture.
cv::Mat1f trackDepth(const CameraSurfaces& surfaces, const Lens& lens, cv::Size size, cv::Mat1i& owner) {
    cv::Mat1f limit;
    if (surfaces.occluders.empty()) return limit;
    limit = cv::Mat1f(size, 1.e30f);
    if (std::any_of(surfaces.occluders.begin(),surfaces.occluders.end(),
                    [](const auto& box){ return !box.texture.empty(); }))
        owner = cv::Mat1i(size,-1);
    Canvas mask{{},limit,owner.empty() ? nullptr : &owner};
    for (const auto& box : surfaces.occluders) {
        ++mask.index;
        Vertex p[8];
        bool visible = true;
        for (int i=0; i<8; ++i) {
            p[i] = lens.project(box.corners[i], {});
            visible &= p[i].z > 1;
        }
        // A crossing track can straddle the near plane. Clip the visible
        // part of each face instead of discarding the whole silhouette.
        if (!visible && surfaces.version<41) continue;
        for (int axis : {1,2,4}) {
            const int u = axis == 1 ? 2 : 1, v = 7 ^ axis ^ u;
            for (int base : {0,axis}) {
                if (!visible) {
                    std::array<V,8> face{box.corners[base],box.corners[base|u],
                                         box.corners[base|u|v],box.corners[base|v]};
                    int n=4;
                    auto clip=[&](float plane,bool near) {
                        std::array<V,8> polygon;
                        int count=0;
                        for (int i=0;i<n;++i) {
                            const auto a=face[i],b=face[(i+1)%n];
                            const float da=(a-lens.eye).dot(lens.forward)-plane;
                            const float db=(b-lens.eye).dot(lens.forward)-plane;
                            if ((da>=0)==near) polygon[count++]=a;
                            if ((da>=0)!=(db>=0)) polygon[count++]=a+(b-a)*(da/(da-db));
                        }
                        n=count;
                        std::copy_n(polygon.begin(),n,face.begin());
                    };
                    clip(.11f,true);
                    clip(lens.far-.001f,false);
                    for (int j=2;j<n;++j)
                        mask.triangle(lens.project(face[0],{}),lens.project(face[j-1],{}),
                                      lens.project(face[j],{}));
                    continue;
                }
                mask.triangle(p[base],p[base|u],p[base|u|v]);
                mask.triangle(p[base],p[base|u|v],p[base|v]);
            }
        }
    }
    return limit;
}

constexpr float trackTolerance = .55f;
bool behindTrack(const cv::Mat1f& limit, int y, int x, float z) {
    return !limit.empty() && z > limit(y,x) + trackTolerance;
}

// A cluster of overlapping splats may have high pixel coverage even when
// the returns span unrelated depths. Check support outside a single footprint.
void filterMap(const cv::Mat1b& fromMap, cv::Mat1f& depth, const cv::Mat1f& limit, bool slender) {
    const int radius = std::max(3,depth.rows/108);
    cv::Mat1b reject(depth.size(),uchar(0));
    cv::parallel_for_(cv::Range(0,depth.rows),[&](cv::Range range) {
      for (int y=range.start; y<range.end; ++y) {
        const auto* src = depth.ptr<float>(y);
        const auto* mask = fromMap.ptr(y);
        auto* dst = reject.ptr(y);
        for (int x=0; x<depth.cols; ++x) {
            const float z = src[x];
            if (!mask[x] || z > 1.e20f) continue;
            if (behindTrack(limit,y,x,z)) {
                dst[x] = 255;
                continue;
            }
            const float tolerance = .25f + .035f*z;
            int votes = 0, valid = 0;
            for (int dy : {-radius,0,radius}) {
                if (unsigned(y+dy) >= unsigned(depth.rows)) continue;
                const auto* row = depth.ptr<float>(y+dy);
                for (int dx : {-radius,0,radius}) {
                    if ((!dx && !dy) || unsigned(x+dx) >= unsigned(depth.cols)) continue;
                    ++valid;
                    votes += std::abs(row[x+dx]-z) < tolerance;
                }
            }
            if (2*votes>valid) continue;
            // Poles can have support along only one axis. Require continuity
            // all the way beyond a single splat on BOTH sides of the pixel.
            bool line=false;
            if (slender && votes>=2) for (auto dir:{cv::Point{0,1},cv::Point{1,0},
                                                     cv::Point{1,1},cv::Point{1,-1}}) {
                if (x<radius*dir.x || x+radius*dir.x>=depth.cols ||
                    y<radius*std::abs(dir.y) || y+radius*std::abs(dir.y)>=depth.rows) continue;
                bool good=true;
                for (int j=radius;j>0;--j) {
                    const int u=dir.x*j,v=dir.y*j;
                    if (std::abs(depth(y+v,x+u)-z)>tolerance ||
                        std::abs(depth(y-v,x-u)-z)>tolerance) { good=false; break; }
                }
                if (good) { line=true; break; }
            }
            if (!line) dst[x]=255;
        }
    }
    },4);
    depth.setTo(1.e30f,reject);
}

// The nearest projected track owns the pixel. Work in a small rectangle per
// vehicle and leave the scene depth untouched, including in filled holes.
void paintVehicles(const CameraSurfaces& surfaces, const Lens& lens, const cv::Mat1i& owner,
                   const cv::Mat1f& limit, const cv::Mat1f& depth, cv::Mat& image) {
    struct Hit { int x,y; float z; const CameraSurfaces::VehicleSample* sample; };
    int painted = 0;
    for (size_t i=0; i<surfaces.occluders.size(); ++i) {
        std::vector<Hit> hits;
        cv::Rect area;
        int radius=0;
        for (const auto& s : surfaces.occluders[i].texture) {
            const auto p = lens.project(s.world,{});
            if (!(p.z>1 && p.x>=0 && p.y>=0 && p.x<image.cols && p.y<image.rows)) continue;
            const int x=int(p.x), y=int(p.y);
            if (owner(y,x)!=int(i) || p.z>limit(y,x)+1.2f || p.z>depth(y,x)+.35f) continue;
            const int r=std::clamp(cvRound(.18f*lens.focal/p.z),2,10);
            hits.push_back({x,y,p.z,&s});
            radius=std::max(radius,r);
            area |= cv::Rect(x-2*r,y-2*r,4*r+1,4*r+1);
        }
        if (hits.empty()) continue;
        area &= cv::Rect({},image.size());
        // Reconstruct a per-object colour field on a coarse grid. Resolve
        // depth before filtering so back faces cannot dominate the same cell.
        const int stride=std::clamp(radius/2,1,5);
        const cv::Size size((area.width+stride-1)/stride,(area.height+stride-1)/stride);
        cv::Mat1f nearest(size,1.e30f);
        cv::Mat4f colors(size,cv::Vec4f::all(0));
        for (const auto& h : hits) {
            float& z=nearest((h.y-area.y)/stride,(h.x-area.x)/stride);
            z=std::min(z,h.z);
        }
        for (const auto& h : hits) {
            const int x=(h.x-area.x)/stride, y=(h.y-area.y)/stride;
            if (h.z>nearest(y,x)+.25f) continue;
            const auto& c=h.sample->bgr;
            const float w=h.sample->weight;
            colors(y,x)+=cv::Vec4f(w*c[0],w*c[1],w*c[2],w);
        }
        cv::GaussianBlur(colors,colors,{9,9},1.8,1.8,cv::BORDER_CONSTANT);
        cv::Mat4f smooth;
        cv::resize(colors,smooth,{size.width*stride,size.height*stride},0,0,cv::INTER_LINEAR);
        for (int y=0; y<area.height; ++y) {
            auto* row=image.ptr<cv::Vec3b>(area.y+y)+area.x;
            const auto* ids=owner.ptr<int>(area.y+y)+area.x;
            const auto* z=depth.ptr<float>(area.y+y)+area.x;
            for (int x=0; x<area.width; ++x) {
                if (z[x]<1.e20f || ids[x]!=int(i)) continue;
                const auto& c=smooth(y,x);
                if (c[3]<.025f) continue;
                const float alpha=.92f*c[3]/(c[3]+.15f);
                for (int k=0; k<3; ++k)
                    row[x][k]=cv::saturate_cast<uchar>((1-alpha)*row[x][k]+alpha*c[k]/c[3]);
                ++painted;
            }
        }
    }
    LOG_INFO_FMT("[VehicleView] painted={}",painted);
}

// Isolate object splats by projected instance and depth. Their colour is
// display-only, never fed back to the static map, depth or temporal history.
void drawInstances(const CameraSurfaces& s,const MeshView& view,const cv::Mat1i& owner,
                   const cv::Mat1f& depth,cv::Mat& img) {
    for (size_t k=0;k<s.occluders.size();++k) {
        const auto& obj=s.occluders[k];
        std::vector<Projected> projected;
        cv::Rect roi;
        for (auto& g:obj.model) {
            Projected p;
            if (!projectSplat(g,view,true,p)) continue;
            roi|=cv::Rect(p.x0,p.y0,p.x1-p.x0+1,p.y1-p.y0+1);
            projected.push_back(p);
        }
        if (roi.empty()) continue;
        cv::Mat1f z(roi.size(),1.e30f);
        cv::Mat4f accum(roi.size(),cv::Vec4f::all(0));
        for (bool blend:{false,true}) for (const auto& p:projected)
            for (int y=p.y0;y<=p.y1;++y) for (int x=p.x0;x<=p.x1;++x) {
                if (owner(y,x)!=int(k) || depth(y,x)+.15f<p.depth) continue;
                const float dist=gaussianDistance(p,x-p.u,y-p.v);
                if (dist>p.cutoff) continue;
                float& front=z(y-roi.y,x-roi.x);
                if (!blend) front=std::min(front,p.depth);
                else if (p.depth<front+.13f)
                    accum(y-roi.y,x-roi.x)+=cv::Vec4f(p.b,p.g,p.r,1)*(p.opacity*std::exp(-.5f*dist));
            }
        for (int i=0;i<roi.height;++i) for (int j=0;j<roi.width;++j) {
            const auto& a=accum(i,j);
            if (a[3]<.08f) continue;
            int y=i+roi.y,x=j+roi.x;
            auto& pixel=img.at<cv::Vec3b>(y,x);
            const float alpha=(depth(y,x)>z(i,j)+.38f?.90f:.28f)*std::min(1.f,a[3]);
            pixel=V(pixel)*(1-alpha)+V(a[0],a[1],a[2])*(alpha/a[3]);
        }
    }
}

void texture(const CameraSurfaces& surfaces,const Lens& lens,Canvas canvas) {
    const int w=surfaces.width,h=surfaces.height;
    std::vector<Vertex> screen(size_t(w)*h);
    std::vector<cv::Mat3b> colors;
    std::vector<cv::Mat1f> depths,weights;
    for (const auto& grid:surfaces.grids) {
        if (surfaces.reality) {
            colors.emplace_back(canvas.image.size());
            depths.emplace_back(canvas.image.size(),1.e30f);
            weights.emplace_back(canvas.image.size(),0.f);
        }
        Canvas layer{surfaces.reality ? cv::Mat(colors.back()) : canvas.image,
                     surfaces.reality ? depths.back() : canvas.depth};
        if (surfaces.reality) layer.quality=&weights.back();
        if (surfaces.pixels.size()==surfaces.grids.size())
            layer.source=&surfaces.pixels[&grid-surfaces.grids.data()];
        for (size_t i=0;i<grid.size();++i) {
            const auto& p=grid[i];
            auto& v=screen[i];
            v=p.camera_z>0 ? lens.project(p.world,p.bgr) : Vertex{};
            if (layer.source) v.uvz=V(4*(i%w)+1.5f,4*(i/w)+1.5f,1)*p.camera_z;
            // Break ties on overlapping coplanar surfaces in favour of the
            // camera looking most directly at the sample.
            const float lateral=(float(i%w)+.5f)/w-.5f;
            v.z*=1.f+.006f*lateral*lateral;
        }
        auto face=[&](int i,int j,int k) {
            const float a=grid[i].camera_z,b=grid[j].camera_z,c=grid[k].camera_z;
            const float near=std::min({a,b,c});
            if (std::max({a,b,c})>near*(near>20.f ? 1.2f : 1.085f)) return;
            // Reject stretched silhouette edges when a single source pixel
            // would cover a long streak in the virtual view.
            const float span=std::max(12.f,lens.focal*.02f);
            if (w>64 && (stretched(screen[i].x,screen[j].x,screen[k].x,span) ||
                         stretched(screen[i].y,screen[j].y,screen[k].y,span))) return;
            if (surfaces.reality && w>64) {
                const float dx=std::max({screen[i].x,screen[j].x,screen[k].x})-
                               std::min({screen[i].x,screen[j].x,screen[k].x});
                const float dy=std::max({screen[i].y,screen[j].y,screen[k].y})-
                               std::min({screen[i].y,screen[j].y,screen[k].y});
                if (badBridge(near,std::max({a,b,c}),std::max(dx,dy),lens.focal,
                              grid[i].kind,grid[j].kind,grid[k].kind)) return;
            }
            layer.triangle(screen[i],screen[j],screen[k]);
        };
        for (int y=1;y<h;++y) for (int x=1;x<w;++x) {
            const int i=y*w+x;
            if (surfaces.reality) layer.confidence=std::round(255.f*lensWeight(x,w));
            auto source=[&](int j){return screen[j].z>0 ? grid[j].camera_z : 0.f;};
            if (flipDiagonal(source(i-w-1),source(i-w),source(i-1),source(i))) {
                face(i-w,i-w-1,i-1);
                face(i-w,i,i-1);
            } else {
                face(i-w-1,i-w,i);
                face(i,i-1,i-w-1);
            }
        }
    }
    if (surfaces.reality) {
        for (int y=0;y<canvas.depth.rows;++y) for (int x=0;x<canvas.depth.cols;++x) {
            float nearest=canvas.depth(y,x);
            for (const auto& z:depths) nearest=std::min(nearest,z(y,x));
            if (nearest>=canvas.depth(y,x)) continue;
            V sum(0,0,0);
            float total=0;
            for (size_t k=0;k<colors.size();++k) {
                const float w=surfaceWeight(depths[k](y,x),nearest,weights[k](y,x));
                if (w<=0) continue;
                sum+=V(colors[k](y,x))*w;
                total+=w;
            }
            if (total>0) {
                canvas.image.at<cv::Vec3b>(y,x)=sum/total;
                canvas.depth(y,x)=nearest;
            }
        }
    }
}

// Reproject the two best historical views into a separate z buffer. A historical
// triangle cannot replace a measured silhouette, nor a tracked foreground object.
void recoverViews(const Render3DConfig& view,const CameraSurfaces& s,const Lens& lens,
                  const cv::Mat1f& limit,cv::Mat& image,cv::Mat1f& depth,bool gpu) {
    auto selected=s.select(lens.eye,lens.forward);
    // Nonadjacent atlas tiles are separated by invalid depth gutters. The
    // atlas has the same depth, track and photometric gates as past frames.
    if (s.atlas) selected.push_back(s.atlas.get());
    if (selected.empty()) return;
    cv::Mat3b color(image.size());
    cv::Mat1f z(image.size());
    if (gpu) {
        const void* grids[3]{};
        const unsigned char* pixels[3]{};
        uint64_t key=0;
        for (size_t j=0;j<selected.size();++j) {
            grids[j]=selected[j]->grid.data();
            pixels[j]=selected[j]->pixels.data;
            key=key*0x9e3779b185ebca87ULL+selected[j]->uid;
        }
        TextureInput input{grids,int(selected.size()),s.width,s.height,nullptr,0,0,true,true};
        if (std::all_of(pixels,pixels+selected.size(),[](auto* p){return p!=nullptr;})) input.pixels=pixels;
        if (!rasterCuda(nullptr,0,meshView(view),&input,key,color.data,z.ptr<float>(),nullptr))
            throw std::runtime_error("Historical texture rasterization failed");
    } else {
        CameraSurfaces past;
        past.width=s.width; past.height=s.height; past.reality=true;
        for (auto* frame:selected) {
            past.grids.push_back(frame->grid);
            if (!frame->pixels.empty()) past.pixels.push_back(frame->pixels);
        }
        z.setTo(1.e30f);
        texture(past,lens,{color,z});
    }
    // Immutable input prevents both scan-order bleed and worker stripe seams.
    const cv::Mat1f original=s.version>=41 ? depth.clone() : cv::Mat1f{};
    cv::Vec2i totals[4]{};
    cv::parallel_for_(cv::Range(0,4),[&](cv::Range range) {
      for (int part=range.start;part<range.end;++part) {
       int filled=0,blended=0;
       for (int y=1+(z.rows-2)*part/4;y<1+(z.rows-2)*(part+1)/4;++y) {
        auto* row=image.ptr<cv::Vec3b>(y);
        for (int x=1;x<z.cols-1;++x) {
            float h=z(y,x);
            if (!(h>1.5f && h<55) || (!limit.empty() && limit(y,x)<1.e20f)) continue;
            float& d=depth(y,x);
            const float eps=.14f+.02f*h;
            if (d>1.e20f) {
                if (s.version>=41) {
                    const float around[]={original(y-1,x),original(y+1,x),original(y,x-1),original(y,x+1)};
                    const float lo=*std::min_element(around,around+4);
                    if (lo<h-eps) continue;
                    int far=0;
                    for (float a:around) far+=a<1.e20f && a>h+2*eps;
                    if (far>=3 && lo>h+2*eps) continue;
                    // Isolated historical fragments cannot start a new silhouette.
                    int votes=0;
                    for (float a:{z(y-1,x),z(y+1,x),z(y,x-1),z(y,x+1)}) votes+=std::abs(a-h)<eps;
                    if (votes<2) continue;
                } else if (std::min({y==1+(z.rows-2)*part/4?d:depth(y-1,x),
                              y==(z.rows-2)*(part+1)/4?d:depth(y+1,x),
                              depth(y,x-1),depth(y,x+1)})<h-eps)
                    continue;
                row[x]=color(y,x); d=h; ++filled;
            } else if (std::abs(h-d)<eps) {
                const V diff=V(color(y,x))-V(row[x]);
                if (diff.dot(diff)>8400) continue;
                const float w=.48f*(1-std::abs(h-d)/eps);
                row[x]=V(row[x])+diff*w;
                ++blended;
            }
        }
    }
       totals[part]={filled,blended};
      }
    });
    auto total=totals[0]+totals[1]+totals[2]+totals[3];
    LOG_INFO_FMT("[Reproject] views={} filled={} blended={}",selected.size(),total[0],total[1]);
}

// Pure rotation: sky has no finite geometry and never feeds TAA depth.
void renderSky(const CameraSurfaces& s,const Lens& lens,const cv::Mat1f& limit,
               const cv::Mat1f& depth,cv::Mat& image) {
    if (s.sky.size()!=s.pixels.size() || s.sky.empty()) return;
    for (int y=0;y<image.rows;++y) {
        const auto base=lens.forward-lens.up*((y-lens.cy)/lens.focal);
        if (base[2]<0) break;
        for (int x=0;x<image.cols;++x) {
            if (depth(y,x)<1.e20f || (!limit.empty() && limit(y,x)<1.e20f)) continue;
            const auto ray=base+lens.right*((x-lens.cx)/lens.focal);
            float best=0;
            for (size_t k=0;k<s.sky.size();++k) {
                const auto p=s.sky[k].rays*ray;
                if (p[2]<=best) continue;
                float u=p[0]/p[2],v=p[1]/p[2];
                if (!(u>=0 && v>=0 && u<4*s.width && v<4*s.height) ||
                    !s.sky[k].mask(int(v)/4,int(u)/4)) continue;
                image.at<cv::Vec3b>(y,x)=s.pixels[k](int(v),int(u));
                best=p[2];
            }
        }
    }
}

void renderRoad(const CameraSurfaces& surfaces,const Lens& lens,Canvas canvas) {
    const auto& road=surfaces.road;
    if (road.empty()) return;
    std::vector<Vertex> row(road.cols), previous(road.cols);
    for (int y=0;y<road.rows;++y) {
        for (int x=0;x<road.cols;++x) {
            const auto& c=road(y,x);
            const auto world=surfaces.road_to_world*V(x,y,1);
            auto& v=row[x];
            v=c[3] ? lens.project({world[0],world[1],world[2]},V(c[0],c[1],c[2])) : Vertex{};
            if (v.z>0) v.z*=.995f;
            if (x && y) {
                canvas.triangle(previous[x-1],previous[x],v);
                canvas.triangle(previous[x-1],v,row[x-1]);
            }
        }
        previous.swap(row);
    }
}

// Reconstruct only missing display colours. In a disocclusion the near surface
// ends at the silhouette, so favour the farther side of the hole. Carry the
// support mass between levels instead of normalizing a nearly empty footprint.
// Resolve collisions only among historical observations. The live depth
// buffer stays authoritative for geometry, perception and the vehicle.
void seedHistory(cv::Mat4f& samples, const cv::Mat1b& holes, const Lens& lens,
                 const std::vector<core::TextureViews>& tiles, int count, const cv::Mat1f& limit) {
    struct Seed { int x, y; float z, score; const core::TextureSample* point; };
    std::vector<Seed> seeds;
    cv::Mat1i index(holes.size(), -1);
    int selected = 0;
    for (const auto& tile : tiles) for (const auto& frame : tile) {
        const float score = textureScore(*frame, lens.eye);
        if (!score) continue;
        ++selected;
        for (const auto& v : frame->samples) {
            const auto p = lens.project({v.x,v.y,v.z}, {});
            if (!(p.z > 1 && p.x >= 0 && p.y >= 0 && p.x < holes.cols && p.y < holes.rows)) continue;
            int x = int(p.x), y = int(p.y);
            if (!holes(y,x) || behindTrack(limit,y,x,p.z)) continue;
            const Seed candidate{x,y,p.z,score * v.quality,&v};
            int& slot = index(y,x);
            if (slot < 0) {
                slot = int(seeds.size());
                seeds.push_back(candidate);
            } else {
                auto& old = seeds[slot];
                // Compare view quality within the same 10 cm surface bin.
                const int layer = int(p.z * 10), previous = int(old.z * 10);
                if (layer < previous || (layer == previous && candidate.score > old.score))
                    old = candidate;
            }
        }
    }
    for (const auto& seed : seeds) {
        const auto& p = *seed.point;
        const float d = std::min(35.f, seed.z);
        const float w = d*d*d * (p.quality / 255.f);
        samples(seed.y/2,seed.x/2) += cv::Vec4f(w*p.b,w*p.g,w*p.r,w);
    }
    LOG_INFO_FMT("[TextureView] selected={} seeds={} holes={}", selected, seeds.size(), count);
}

// Project recent static RGB-D observations only into missing display pixels.
// The nearest valid observation wins. Never overwrite current geometry, use
// synthesized depth in later frames, or fill a live tracked silhouette.
void recoverHistory(cv::Mat4f& samples,const cv::Mat1f& depth,const Lens& lens,
                    const CameraSurfaces& surfaces,const cv::Mat1f& limit) {
    if (surfaces.keyframes.empty()) return;
    cv::Mat1f nearest(depth.size(),1.e30f);
    cv::Mat4f colors(depth.size());
    std::vector<cv::Point> hits;
    float age=1.f;
    for (const auto& frame:surfaces.keyframes) {
      for (const auto& sample:*frame) {
        const auto p=lens.project(sample.world,{});
        if (!(p.z>1 && p.x>=1 && p.y>=1 && p.x<depth.cols-2 && p.y<depth.rows-2)) continue;
        const int x=cvRound(p.x),y=cvRound(p.y);
        if (depth(y,x)<1.e20f || (!limit.empty() && limit(y,x)<1.e20f)) continue;
        const float eps=.12f+.02f*p.z;
        if (nearest(y,x)<=p.z+eps) continue;
        // Reject a sample that would leak through the edge of a nearer occluder.
        if (std::min({depth(y-1,x),depth(y+1,x),depth(y,x-1),depth(y,x+1)})<p.z-eps) continue;
        if (nearest(y,x)>1.e20f) hits.emplace_back(x,y);
        nearest(y,x)=p.z;
        colors(y,x)=cv::Vec4f(sample.bgr[0],sample.bgr[1],sample.bgr[2],age);
      }
      age*=.65f;
    }
    // Combine with the depth-weighted pyramid instead of painting isolated
    // single-pixel dots. This prevents subpixel motion from producing sparkle.
    for (const auto& p:hits) {
        auto c=colors(p);
        const float d=std::min(35.f,nearest(p));
        const float weight=c[3]*d*d*d;
        c[3]=1;
        samples(p.y/2,p.x/2)+=c*weight;
    }
    LOG_INFO_FMT("[RealityView] history_pixels={}",hits.size());
}

int fillGaps(cv::Mat& image, const cv::Mat1f& depth,const Lens& lens,const CameraSurfaces& surfaces,
              const std::vector<core::TextureViews>& tiles, const cv::Mat1f& limit) {
    const cv::Mat1b holes=depth>1.e20f;
    const int count=cv::countNonZero(holes);
    if (!count) return 0;
    if (size_t(count)==image.total()) {
        // The last unsupported splat may have been removed by filterMap.
        image.setTo(cv::Scalar(16,12,12));
        return count;
    }
    // Accumulate directly at half resolution. Only holes need a full-size
    // estimate, so avoid allocating two screen-sized float4 buffers.
    cv::Mat4f samples((image.rows+1)/2,(image.cols+1)/2,cv::Vec4f::all(0));
    cv::parallel_for_(cv::Range(0,samples.rows),[&](cv::Range range) {
      for (int y=2*range.start;y<std::min(2*range.end,image.rows);++y) {
        const auto* z=depth.ptr<float>(y);
        const auto* src=image.ptr<cv::Vec3b>(y);
        auto* dst=samples.ptr<cv::Vec4f>(y/2);
        for (int x=0;x<image.cols;++x) {
            if (z[x]>1.e20f) continue;
            const float d=std::clamp(z[x],2.f,35.f);
            const float w=d*d*d;
            dst[x/2]+=cv::Vec4f(w*src[x][0],w*src[x][1],w*src[x][2],w);
        }
    }
    },4);
    // Seeds inform the colour pyramid only. They never become metric depth
    // or enter a later frame as additional observations.
    if (surfaces.reality) recoverHistory(samples,depth,lens,surfaces,limit);
    for (const auto& v:surfaces.background) {
        const auto p=lens.project(v.world,{});
        if (!(p.z>1 && p.x>=0 && p.y>=0 && p.x<image.cols && p.y<image.rows)) continue;
        const int x=int(p.x), y=int(p.y);
        if (!holes(y,x) || behindTrack(limit,y,x,p.z)) continue;
        const float d=std::min(35.f,p.z);
        const float w=.6f*d*d*d;
        samples(y/2,x/2)+=cv::Vec4f(w*v.bgr[0],w*v.bgr[1],w*v.bgr[2],w);
    }
    if (!tiles.empty()) seedHistory(samples, holes, lens, tiles, count, limit);
    std::vector<cv::Mat4f> levels{samples};
    while (samples.rows>1 || samples.cols>1) {
        cv::Mat4f reduced;
        cv::pyrDown(samples,reduced);
        levels.push_back(reduced);
        samples=reduced;
    }
    cv::Mat4f estimate=levels.back();
    for (int i=int(levels.size())-2;i>=0;--i) {
        auto& level=levels[i];
        cv::Mat4f expanded;
        cv::resize(estimate,expanded,level.size(),0,0,cv::INTER_LINEAR);
        cv::addWeighted(level,.52,expanded,.48,0,level);
        estimate=level;
    }
    cv::parallel_for_(cv::Range(0,image.rows),[&](cv::Range range) {
      for (int y=range.start;y<range.end;++y) {
        auto* row=image.ptr<cv::Vec3b>(y);
        const auto* mask=holes.ptr(y);
        const auto* a=estimate.ptr<cv::Vec4f>(y/2);
        const auto* b=estimate.ptr<cv::Vec4f>(std::clamp(y/2+(y%2?1:-1),0,estimate.rows-1));
        for (int x=0;x<image.cols;++x) if (mask[x]) {
            const int i=x/2, k=std::clamp(i+(x%2?1:-1),0,estimate.cols-1);
            // Bilinear weights at the centres of the original 2x2 samples.
            // The factor of 16 cancels during normalization.
            const auto c=9.f*a[i]+3.f*(a[k]+b[i])+b[k];
            if (!(c[3]>0)) continue;
            for (int j=0;j<3;++j) row[x][j]=cv::saturate_cast<uchar>(c[j]/c[3]);
        }
    }
    },4);
    return count;
}
// Generic, display-only crossover in ego coordinates (metres). Faces share
// the scene depth test so nearby poles and vehicles can occlude the body.
void drawVehicle(const core::TemporalOccupancyPacket& pose,float height,
                 const Lens& lens,Canvas canvas,const VehicleAsset* asset,VehicleMotion motion,
                 bool shadow=true,const VehicleLayer* body=nullptr,float ambient=1,
                 const VehicleLight* probe=nullptr,std::vector<VehicleFace>* batch=nullptr) {
    const V base(pose.ego_x,pose.ego_y,pose.ego_z-height);
    const V f(std::cos(pose.ego_yaw),std::sin(pose.ego_yaw),0), l(-f[1],f[0],0);
    auto vertex=[&](V p,V color) {
        return lens.project(base+f*p[0]+l*p[1]+V(0,0,p[2]),color);
    };
    auto panel=[&](V a,V b,V c,V d,V low,V high) {
        const auto p=vertex(a,low),q=vertex(b,low),r=vertex(c,high),s=vertex(d,high);
        canvas.triangle(p,q,r);
        canvas.triangle(p,r,s);
    };
    // Soft contact shadow on the road.
    std::vector<cv::Point> hull;
    for (float x:{-2.42f,2.42f}) for (float y:{-1.06f,1.06f}) {
        auto v=vertex({x,x>0 ? -y:y,0},{});
        if (v.z) hull.emplace_back(cvRound(v.x),cvRound(v.y));
    }
    if (shadow && hull.size()==4) {
        const float sigma=std::clamp(lens.focal/float(cv::norm(base-lens.eye))*.14f,1.f,24.f);
        // Restrict the wide blur to the shadow footprint and its filter support.
        const int pad=cvCeil(4*sigma);
        auto roi=cv::boundingRect(hull);
        roi+=cv::Size(2*pad,2*pad);
        roi-=cv::Point(pad,pad);
        roi&=cv::Rect({},canvas.image.size());
        if (!roi.empty()) {
            cv::Mat1b shadow(roi.size(),uchar(0));
            for (auto& p:hull) p-=roi.tl();
            cv::fillConvexPoly(shadow,hull,150);
            if (asset && sigma>=4 && shadow.cols>8 && shadow.rows>8) {
                cv::Mat small;
                cv::resize(shadow,small,{},.25,.25,cv::INTER_AREA);
                cv::GaussianBlur(small,small,{},sigma*.25);
                cv::resize(small,shadow,shadow.size());
            } else cv::GaussianBlur(shadow,shadow,{},sigma);
            for (int j=0;j<shadow.rows;++j) for (int i=0;i<shadow.cols;++i) {
                if (!shadow(j,i)) continue;
                const int x=roi.x+i,y=roi.y+j;
                const auto ray=lens.forward+lens.right*((x-lens.cx)/lens.focal)-lens.up*((y-lens.cy)/lens.focal);
                if (ray[2]<0 && (base[2]-lens.eye[2])/ray[2]<canvas.depth(y,x)+.35f)
                    canvas.image.at<cv::Vec3b>(y,x)*=1-shadow(j,i)/255.f;
            }
        }
    }
    if (body) {
        if (!body->coverage.empty()) {
            for (int y=0;y<body->z.rows;++y) {
                const auto* src=body->color.ptr<cv::Vec3b>(y);
                const auto* z=body->z.ptr<float>(y);
                const auto* coverage=body->coverage.ptr<uchar>(y);
                auto* dst=canvas.image.ptr<cv::Vec3b>(y+body->origin.y)+body->origin.x;
                auto* depth=canvas.depth.ptr<float>(y+body->origin.y)+body->origin.x;
                for (int x=0;x<body->z.cols;++x) {
                    if (!coverage[x] || z[x]>=depth[x]) continue;
                    const int n=coverage[x];
                    constexpr int samples=VehicleDevice::samples;
                    if(n==samples) dst[x]=src[x];
                    else for (int c=0;c<3;++c)
                        dst[x][c]=(n*src[x][c]+(samples-n)*dst[x][c]+samples/2)/samples;
                    if (2*n>=samples) depth[x]=z[x];
                }
            }
            return;
        }
        const cv::Mat1b visible=body->z<canvas.depth;
        body->color.copyTo(canvas.image,visible);
        body->z.copyTo(canvas.depth,visible);
        return;
    }
    if (asset) {
        // Vertex lighting in linear space. Analytic sky/ground reflection,
        // Schlick Fresnel and roughness-dependent sun glint.
        std::vector<Vertex> screen;
        const V sun=cv::normalize(V(-.52f,.45f,.78f));
        for (const auto& part:asset->parts) {
            screen.resize(part.vertices.size());
            const float steer=part.hub[0]>0 ? motion.steer : 0;
            const float cs=std::cos(steer),ss=std::sin(steer);
            const float cr=std::cos(motion.roll),sr=std::sin(motion.roll);
            auto spin=[&](V v) {
                const float x=v[0]*cr+v[2]*sr;
                return V(cs*x-ss*v[1],ss*x+cs*v[1],v[2]*cr-v[0]*sr);
            };
            for (size_t i=0;i<screen.size();++i) {
                V p=part.vertices[i],n=part.normals[i];
                if (part.hub[0]) { p=part.hub+spin(p-part.hub); n=spin(n); }
                const V world=base+f*p[0]+l*p[1]+V(0,0,p[2]);
                n=f*n[0]+l*n[1]+V(0,0,n[2]);
                const V v=cv::normalize(lens.eye-world);
                if (v.dot(n)<0) n=-n;
                const float nv=std::min(1.f,v.dot(n)),r=part.roughness;
                const V refl=n*(2*nv)-v;
                float sky=std::clamp(.47f+1.6f*refl[2],0.f,1.f);
                const float sunspot=std::pow(std::max(0.f,refl.dot(sun)),10.f+120*(1-r));
                const V env=V(.09f,.085f,.08f)*(1-sky)+V(1,.82f,.68f)*sky;
                const float fresnel=std::pow(1-nv,5.f);
                const V spec=V::all(.04f)+part.base*(part.metallic*.55f);
                V light=part.base*(.34f+.21f*n[2]+.62f*std::max(0.f,sun.dot(n)))+
                    (env+V::all(sunspot*1.7f)).mul(spec*(1-fresnel)+V::all(fresnel))*(1-r*.9f);
                if (probe && r<.55f) {
                    const V incident=probe->sample(refl,env*(.48f+.36f*sky));
                    const V coat=V::all(.065f)+part.base*(part.metallic*.48f);
                    const V gloss=coat*(1-fresnel)+V::all(fresnel);
                    const float diffuse=.34f+.19f*n[2]+.46f*std::max(0.f,sun.dot(n));
                    light=part.base*diffuse+
                        (incident+V::all(sunspot*.65f)).mul(gloss)*(1-r*.95f);
                }
                // Exposure affects reflected light but never dims emitters.
                light*=ambient*std::clamp(.49f+.74f*p[2],.46f,1.f);
                light+=part.emit*1.1f;
                for (float& c:light.val) c=255*std::sqrt(std::clamp(c,0.f,1.f));
                screen[i]=lens.project(world,light);
            }
            for (auto t:part.triangles) {
                if (batch) batch->push_back({lit(screen[t[0]]),lit(screen[t[1]]),lit(screen[t[2]])});
                else canvas.triangle(screen[t[0]],screen[t[1]],screen[t[2]]);
            }
        }
        return;
    }
    const V black(23,20,18),glass(54,44,36),sky(121,107,94),silver(181,177,170);
    // Horizontal octagonal sections with a raked windscreen and tailgate.
    struct Ring { float rear,nose,width,z; V color; };
    const Ring rings[]={
        {-2.13f,2.19f,.86f,.17f,black},{-2.27f,2.32f,.94f,.34f,{56,51,46}},
        {-2.29f,2.31f,.95f,.39f,{111,104,97}},{-2.27f,2.29f,.96f,.76f,silver},
        {-2.23f,2.15f,.93f,.87f,{231,228,221}},{-2.19f,1.32f,.91f,.99f,{207,202,195}},
        {-2.17f,1.30f,.90f,1.02f,black},{-1.78f,.49f,.75f,1.50f,glass},
        {-1.76f,.46f,.74f,1.53f,black},{-1.70f,.40f,.69f,1.57f,{226,223,217}}
    };
    auto ring=[](Ring r) {
        const float a=r.rear,b=r.nose,w=r.width,z=r.z;
        return std::array<V,8>{{{a,-w+.17f,z},{a,w-.17f,z},{a+.2f,w,z},{b-.24f,w,z},
                                {b,w-.2f,z},{b,-w+.2f,z},{b-.24f,-w,z},{a+.2f,-w,z}}};
    };
    for (int i=1;i<10;++i) {
        const auto a=ring(rings[i-1]),b=ring(rings[i]);
        for (int j=0;j<8;++j) {
            const int k=(j+1)%8;
            const float shade=j==0?.84f:j==2?.78f:j==6?.92f:1.f;
            panel(a[j],a[k],b[k],b[j],rings[i-1].color*shade,
                  (i==7 ? sky : rings[i].color)*shade);
        }
    }
    const auto top=ring(rings[9]);
    for (int i=0;i<8;++i)
        canvas.triangle(vertex(top[i],rings[9].color),vertex(top[(i+1)%8],rings[9].color),
                        vertex({-.65f,0,1.61f},{252,249,243}));
    panel({-1.44f,-.59f,1.615f},{-1.44f,.59f,1.615f},{.24f,.59f,1.615f},{.24f,-.59f,1.615f},
          glass,sky);
    panel({-2.30f,-.76f,.71f},{-2.30f,.76f,.71f},{-2.26f,.76f,.795f},{-2.26f,-.76f,.795f},
          black,{36,34,135});
    panel({-2.30f,-.23f,.46f},{-2.30f,.23f,.46f},{-2.30f,.23f,.59f},{-2.30f,-.23f,.59f},
          silver,{245,243,228});
    panel({2.34f,-.65f,.28f},{2.34f,.65f,.28f},{2.34f,.62f,.5f},{2.34f,-.62f,.5f},
          black,glass);
    for (float s:{-1.f,1.f}) {
        panel({-2.31f,.42f*s,.73f},{-2.31f,.78f*s,.73f},{-2.25f,.76f*s,.84f},{-2.25f,.49f*s,.81f},
              {12,10,161},{60,64,255});
        panel({2.32f,.34f*s,.71f},{2.32f,.76f*s,.71f},{2.25f,.75f*s,.79f},{2.25f,.39f*s,.775f},
              sky,{255,252,233});
        panel({-.59f,.91f*s,1},{-.49f,.91f*s,1},{-.50f,.76f*s,1.52f},{-.60f,.76f*s,1.52f},black,black);
        panel({.85f,.87f*s,1.01f},{.85f,1.13f*s,1.02f},{.89f,1.10f*s,1.12f},{.89f,.87f*s,1.13f},black,silver);
        for (float ax:{-1.44f,1.46f}) {
            auto wheel=[&](int i,float radius,float width) {
                const float theta=i*float(CV_PI)/16;
                return V(ax+radius*std::cos(theta),width*s,.35f+radius*std::sin(theta));
            };
            for (int i=0;i<32;++i) {
                panel(wheel(i,.35f,.73f),wheel(i+1,.35f,.73f),
                      wheel(i+1,.35f,.98f),wheel(i,.35f,.98f),black,black);
                panel(wheel(i,.36f,.98f),wheel(i+1,.36f,.98f),
                      wheel(i+1,.23f,.99f),wheel(i,.23f,.99f),black,{45,41,40});
                canvas.triangle(vertex(wheel(i,.23f,.99f),silver),vertex(wheel(i+1,.23f,.99f),silver),
                                vertex(wheel(i,0,1),i%4==0 ? silver:black));
            }
        }
    }
}
} // namespace

MeshView meshView(const Render3DConfig& view) {
    const Lens lens(view);
    MeshView mesh{};
    mesh.width=view.width;
    mesh.height=view.height;
    mesh.focal=lens.focal;
    mesh.far_plane=lens.far;
    std::copy_n(lens.eye.val,3,mesh.eye);
    std::copy_n(lens.right.val,3,mesh.axes);
    std::copy_n(lens.up.val,3,mesh.axes+3);
    std::copy_n(lens.forward.val,3,mesh.axes+6);
    return mesh;
}

void paintNavigationOverlay(const NavigationOverlay& navigation,
                            const core::TemporalOccupancyPacket& pose,
                            const Render3DConfig& view, const cv::Mat1f& depth,
                            cv::Mat& image, float time) {
    if (!(view.width > 0 && view.height > 0 && view.fov_deg > 0.0f) ||
        image.empty() || navigation.route().size() < 2)
        return;
    const Lens lens(view);
    cv::Mat1f limit = depth.empty() ? cv::Mat1f(image.size(), 1.0e30f) : depth.clone();
    const auto simulated = time >= 0 ? navigation.pose_at_time(time)
        : navigation.pose_at_progress(navigation.progress_at(pose.ego_x, pose.ego_y));
    const float progress = simulated.route_s;
    // Route elevations come from semantic road voxels. Align their vertical
    // offset to the recorded vehicle's road plane, preserving route slope.
    const float ground_bias =
        pose.ego_z - 1.84f - simulated.z;
    const cv::Vec3f planned(207, 198, 86);   // cyan: not yet travelled
    const cv::Vec3f travelled(78, 84, 80);   // muted warm grey
    const cv::Vec3f closed_loop(72, 168, 242);  // amber: simulated path
    struct RouteEdge {
        Vertex left, right;
        float arc = 0.0f;
    };
    const auto& route = navigation.route();
    std::vector<RouteEdge> edges(route.size());
    for (size_t i = 0; i < route.size(); ++i) {
        const auto& point = route[i];
        const auto& prev = route[i ? i - 1 : i];
        const auto& next = route[i + 1 < route.size() ? i + 1 : i];
        cv::Vec2f tangent(next.x - prev.x, next.y - prev.y);
        const float tangent_length = std::hypot(tangent[0], tangent[1]);
        tangent = tangent_length > 1e-5f ? tangent * (1.0f / tangent_length)
                                        : cv::Vec2f(1.0f, 0.0f);
        const cv::Vec2f side(-tangent[1], tangent[0]);
        const float z = point.z + ground_bias + 0.07f;
        const float half_width = std::clamp(0.17f + 0.08f * point.clearance, 0.24f, 0.42f);
        edges[i].arc = point.arc;
        edges[i].left = lens.project(
            {point.x + side[0] * half_width, point.y + side[1] * half_width, z}, {});
        edges[i].right = lens.project(
            {point.x - side[0] * half_width, point.y - side[1] * half_width, z}, {});
    }
    Canvas route_canvas{image, limit, nullptr};
    for (size_t i = 1; i < edges.size(); ++i) {
        const auto& a = edges[i - 1];
        const auto& b = edges[i];
        if (!(a.left.z > 0.0f && a.right.z > 0.0f && b.left.z > 0.0f && b.right.z > 0.0f))
            continue;
        const float mid = 0.5f * (a.arc + b.arc);
        const cv::Vec3f color = mid <= progress ? travelled : planned;
        route_canvas.triangle({a.left.x, a.left.y, a.left.z, color},
                              {a.right.x, a.right.y, a.right.z, color},
                              {b.right.x, b.right.y, b.right.z, color});
        route_canvas.triangle({a.left.x, a.left.y, a.left.z, color},
                              {b.right.x, b.right.y, b.right.z, color},
                              {b.left.x, b.left.y, b.left.z, color});
    }

    // The closed-loop path is sampled from its own trajectory up to the same
    // spatial route progress. It is independent of the recorded ego path.
    struct PathEdge {
        Vertex left, right;
    };
    const float step = std::max(0.4f, navigation.length() / 600.0f);
    std::vector<PathEdge> actual;
    for (float s = 0.0f; s <= progress + 1e-5f; s += step) {
        const auto sample = navigation.pose_at_progress(std::min(s, progress));
        const auto before = navigation.pose_at_progress(std::max(0.0f, s - step * 0.25f));
        const auto after =
            navigation.pose_at_progress(std::min(progress, s + step * 0.25f));
        cv::Vec2f tangent(after.x - before.x, after.y - before.y);
        const float length = std::hypot(tangent[0], tangent[1]);
        tangent = length > 1e-5f ? tangent * (1.0f / length) : cv::Vec2f(1.0f, 0.0f);
        const cv::Vec2f side(-tangent[1], tangent[0]);
        const float z = sample.z + ground_bias + 0.115f;
        PathEdge edge;
        edge.left = lens.project({sample.x + side[0] * 0.10f,
                                  sample.y + side[1] * 0.10f, z}, closed_loop);
        edge.right = lens.project({sample.x - side[0] * 0.10f,
                                   sample.y - side[1] * 0.10f, z}, closed_loop);
        actual.push_back(edge);
    }
    for (size_t i = 1; i < actual.size(); ++i) {
        const auto& a = actual[i - 1];
        const auto& b = actual[i];
        if (!(a.left.z > 0.0f && a.right.z > 0.0f && b.left.z > 0.0f && b.right.z > 0.0f))
            continue;
        route_canvas.triangle(a.left, a.right, b.right);
        route_canvas.triangle(a.left, b.right, b.left);
    }

    auto visible = [&](const Vertex& p, float tolerance = 0.8f) {
        if (!(p.z > 0.0f) || p.x < 0.0f || p.y < 0.0f ||
            p.x >= image.cols || p.y >= image.rows)
            return false;
        return p.z <= limit(int(p.y), int(p.x)) + tolerance;
    };
    auto marker = [&](float x, float y, float z, const cv::Vec3f& color,
                      const char* label) {
        const auto base = lens.project({x, y, z + ground_bias + 0.12f}, {});
        const auto top = lens.project({x, y, z + ground_bias + 1.35f}, {});
        if (!visible(base, 1.0f) || !(top.z > 0.0f)) return;
        const cv::Point a(cvRound(base.x), cvRound(base.y));
        const cv::Point b(cvRound(top.x), cvRound(top.y));
        cv::line(image, a, b, cv::Scalar(15, 18, 16), 4, cv::LINE_AA);
        cv::line(image, a, b, cv::Scalar(color[0], color[1], color[2]), 2, cv::LINE_AA);
        cv::circle(image, b, 5, cv::Scalar(15, 18, 16), -1, cv::LINE_AA);
        cv::circle(image, b, 3, cv::Scalar(color[0], color[1], color[2]), -1, cv::LINE_AA);
        cv::putText(image, label, b + cv::Point(8, 4), cv::FONT_HERSHEY_SIMPLEX, .38,
                    cv::Scalar(240, 242, 236), 1, cv::LINE_AA);
    };
    marker(route.front().x, route.front().y, route.front().z,
           cv::Vec3f(108, 196, 134), "START");
    marker(route.back().x, route.back().y, route.back().z,
           cv::Vec3f(242, 168, 72), "GOAL");

    const auto* local = time >= 0 ? navigation.local_at_time(time) : navigation.local_at_progress(progress);
    if (local) {
        const cv::Vec3f green(90, 244, 94);
        const auto& points = local->points;
        for (size_t i = 1; i < points.size(); ++i) {
            const auto& a = points[i - 1];
            const auto& b = points[i];
            const float dx = b[0] - a[0], dy = b[1] - a[1];
            const float length = std::hypot(dx, dy);
            if (length < 1e-5f) continue;
            const cv::Vec3f side(-dy * .15f / length, dx * .15f / length, 0);
            const cv::Vec3f lift(0, 0, ground_bias + .16f);
            const auto al = lens.project(a + lift + side, green);
            const auto ar = lens.project(a + lift - side, green);
            const auto bl = lens.project(b + lift + side, green);
            const auto br = lens.project(b + lift - side, green);
            if (std::min({al.z, ar.z, bl.z, br.z}) <= 0) continue;
            route_canvas.triangle(al, ar, br);
            route_canvas.triangle(al, br, bl);
        }
        const auto& target = local->target;
        if (navigation.length() - progress > 1.f)
            marker(target[0], target[1], target[2], {45, 221, 255}, "TARGET");
    }

    // Draw closed-loop vehicle as a raised cyan wireframe. The recorded ego
    // vehicle remains rendered by the existing solid model below this layer.
    const float c = std::cos(simulated.yaw), s = std::sin(simulated.yaw);
    const float half_l = navigation.vehicle_length() * 0.5f;
    const float half_w = navigation.vehicle_width() * 0.5f;
    const float base_z = simulated.z + ground_bias + 0.12f;
    std::array<cv::Point, 8> projected;
    bool vehicle_visible = true;
    for (int corner = 0; corner < 8; ++corner) {
        const float lx = corner & 1 ? half_l : -half_l;
        const float ly = corner & 2 ? half_w : -half_w;
        const float lz = corner & 4 ? 1.55f : 0.0f;
        const cv::Vec3f world{simulated.x + c * lx - s * ly,
                              simulated.y + s * lx + c * ly, base_z + lz};
        const auto p = lens.project(world, {});
        if (!(p.z > 0.0f) || p.x < 0.0f || p.y < 0.0f ||
            p.x >= image.cols || p.y >= image.rows) {
            vehicle_visible = false;
            break;
        }
        projected[corner] = {cvRound(p.x), cvRound(p.y)};
    }
    if (vehicle_visible) {
        const cv::Scalar ink(15, 18, 16), color(207, 198, 86);
        for (int corner = 0; corner < 8; ++corner)
            for (int bit : {1, 2, 4}) {
                if (corner & bit) continue;
                const int other = corner | bit;
                cv::line(image, projected[corner], projected[other], ink, 4, cv::LINE_AA);
                cv::line(image, projected[corner], projected[other], color, 2, cv::LINE_AA);
            }
        const auto label_anchor = projected[4 + 1];
        const std::string tag = cv::format("SIM %.1f m/s", simulated.speed);
        const int width = cv::getTextSize(tag, cv::FONT_HERSHEY_SIMPLEX, .38, 1,
                                          nullptr).width + 12;
        cv::Rect panel(label_anchor.x - width / 2, label_anchor.y - 22, width, 18);
        panel &= cv::Rect({}, image.size());
        if (panel.width == width && panel.height == 18) {
            cv::rectangle(image, panel, ink, -1);
            cv::putText(image, tag, panel.tl() + cv::Point(6, 13),
                        cv::FONT_HERSHEY_SIMPLEX, .38, color, 1, cv::LINE_AA);
        }
    }

    const bool frozen = navigation.recording_duration() >= 0 && time > navigation.recording_duration();
    const std::string status = (time >= 0 ? cv::format("SIM %.2fs%s  |  ", time,
        frozen ? " FROZEN BACKGROUND" : "") : std::string{}) + cv::format(
        "GLOBAL ROUTE %.1f m  |  SIM PROGRESS %.1f m  |  SPEED %.1f km/h  |  CTE %.2f m",
        navigation.length(), progress, simulated.speed * 3.6f,
        std::abs(simulated.cross_track));
    const int text_width =
        cv::getTextSize(status, cv::FONT_HERSHEY_SIMPLEX, .39, 1, nullptr).width;
    const cv::Rect panel(14, 52, std::min(image.cols - 28, text_width + 18), 26);
    if (panel.x + panel.width <= image.cols && panel.y + panel.height < image.rows) {
        auto region = image(panel);
        cv::addWeighted(region, .24,
                        cv::Mat(region.size(), region.type(), cv::Scalar(34, 25, 17)),
                        .76, 0, region);
        cv::putText(image, status, panel.tl() + cv::Point(9, 18),
                    cv::FONT_HERSHEY_SIMPLEX, .39, cv::Scalar(242, 244, 238),
                    1, cv::LINE_AA);
    }
}


// Snapshot ownership stays with Scene::render. GPU work finishes before the
// borrowed input arrays, selection and track masks go out of scope.
VehicleLayer prepareVehicle(const Render3DConfig& view,const core::TemporalOccupancyPacket& pose,
                            float height,const VehicleAsset& asset,VehicleMotion motion,float ambient,
                            const CameraSurfaces* lighting,VehicleDevice* device) {
    VehicleLayer layer;
    Lens lens(view);
    if (lighting && device) {
        // Supersample just the projected model. Keep the scene at its native
        // resolution and cap GPU workspace when the camera moves inside the car.
        const V base(pose.ego_x,pose.ego_y,pose.ego_z-height);
        const V f(std::cos(pose.ego_yaw),std::sin(pose.ego_yaw),0),l(-f[1],f[0],0);
        float left=view.width,right=0,top=view.height,bottom=0;
        bool clipped=false;
        for (const auto& part:asset.parts) for (const V& v:part.vertices) {
            auto p=lens.project(base+f*v[0]+l*v[1]+V(0,0,v[2]),{});
            if(!p.z) {clipped=true; continue;}
            const float pad=part.hub[0] ? .3f*lens.focal/p.z+2 : 2;
            left=std::min(left,p.x-pad); right=std::max(right,p.x+pad);
            top=std::min(top,p.y-pad); bottom=std::max(bottom,p.y+pad);
        }
        const cv::Rect roi(cv::Point(cvFloor(std::max(0.f,left)),cvFloor(std::max(0.f,top))),
                           cv::Point(cvCeil(std::min(float(view.width),right)),
                                     cvCeil(std::min(float(view.height),bottom))));
        if (!clipped && left<right && top<bottom && roi.area()>0 && roi.area()<=500000) {
            const VehicleLight probe(lighting);
            constexpr int scale=VehicleDevice::scale;
            lens.cx=scale*(lens.cx-roi.x+.5f)-.5f;
            lens.cy=scale*(lens.cy-roi.y+.5f)-.5f;
            lens.focal*=scale;
            std::vector<VehicleFace> faces;
            size_t count=0;
            for (const auto& part:asset.parts) count+=part.triangles.size();
            faces.reserve(count);
            layer.origin=roi.tl();
            layer.color.create(roi.size());
            layer.z.create(roi.size());
            layer.coverage.create(roi.size());
            drawVehicle(pose,height,lens,{layer.color,layer.z},&asset,motion,false,nullptr,ambient,&probe,&faces);
            if (!device->render(faces.data(),faces.size(),roi.width,roi.height,layer.color.data,
                                layer.z.ptr<float>(),layer.coverage.data))
                throw std::runtime_error("Failed to rasterize the ego vehicle");
            return layer;
        }
    }
    layer.color.create(view.height,view.width);
    layer.z=cv::Mat1f(view.height,view.width,1.e30f);
    drawVehicle(pose,height,Lens(view),{layer.color,layer.z},&asset,motion,false,nullptr,ambient);
    return layer;
}

cv::Mat1f renderResident(const Render3DConfig& view,const CameraSurfaces& s,DisplayBatch& batch,
                    cv::Mat& img,cv::Mat1f& depth,TemporalResolve& history) {
    const Lens lens(view);
    cv::Mat1i owner;
    const auto limit=trackDepth(s,lens,img.size(),owner);
    batch.limit=limit.empty()?nullptr:limit.ptr<float>();
    auto selected=s.select(lens.eye,lens.forward);
    if (s.atlas) selected.push_back(s.atlas.get());
    std::vector<const void*> grids;
    std::vector<const unsigned char*> pixels;
    for (const auto* frame:selected) {
        if (frame->grid.size()!=size_t(s.width)*s.height ||
            frame->pixels.size()!=cv::Size(4*s.width,4*s.height) || !frame->pixels.isContinuous()) continue;
        grids.push_back(frame->grid.data());
        pixels.push_back(frame->pixels.data);
        batch.history_id=batch.history_id*0x9e3779b185ebca87ULL+frame->uid;
    }
    batch.past={grids.data(),int(grids.size()),s.width,s.height,nullptr,0,0,true,true,pixels.data()};
    if (s.sky.size()==s.grids.size() && s.sky.size()<=6) {
        batch.sky_count=int(s.sky.size());
        for (int i=0;i<batch.sky_count;++i)
            std::copy_n(s.sky[i].rays.val,9,batch.sky[i]);
    }
    if (!history.resident) {
        history.device.reset();
        history.rgb.release();
        history.z.release();
        history.resident=makeDisplayDevice();
    }
    DisplayStats stats;
    if (!history.resident->render(batch,img.data,depth.ptr<float>(),stats))
        throw std::runtime_error("Native CUDA composition failed");
    history.source=batch.pose_source;
    history.id=batch.frame;
    history.old=batch.camera;
    LOG_INFO_FMT("[SurfaceResolve] frame={} missing={} reprojected={} bracketed={} sky={}",
                 batch.frame,stats.missing,stats.reprojected,stats.bracketed,stats.sky);
    if (!owner.empty()) {
        paintVehicles(s,lens,owner,limit,depth,img);
        drawInstances(s,batch.camera,owner,depth,img);
    }
    if (s.version>=59) sceneLight(s,batch.camera,depth,img);
    return limit;
}

void composite(const Render3DConfig& view,const core::TemporalOccupancyPacket& pose,
               const CameraSurfaces* surfaces,bool vehicle,cv::Mat1b from_map,cv::Mat& img,cv::Mat1f& depth,
               const Perception* perception,Layers layers,
               const std::vector<core::TextureViews>& tiles,
               const NavigationOverlay* navigation, float time, TemporalResolve* history,
               const VehicleAsset* asset, VehicleMotion wheels, const Render3DConfig* output, bool gpu,bool resolved,
               const VehicleLayer* body) {
    const Lens lens(view);
    if (!resolved && surfaces && !surfaces->grids.empty()) {
        if (history) history->resident.reset();
        // Prefer current camera texture over nearby map samples. Keep closer
        // occluders and use the map in gaps between source views.
        if (from_map.empty()) {
            cv::Mat1f limit=depth*1.65f+.45f;
            cv::Mat1f front=limit.clone();
            texture(*surfaces,lens,{img,front});
            renderRoad(*surfaces,lens,{img,front});
            from_map=front==limit;
            front.copyTo(depth,~from_map);
        }
        // Sparse foreground returns seen through depth cracks can be isolated.
        // Keep supported samples, interpolate the remainder with their neighbours.
        cv::Mat1i owner;
        const auto limit = trackDepth(*surfaces,lens,img.size(),owner);
        filterMap(from_map,depth,limit,surfaces->version>=41);
        if (surfaces->atlas || !surfaces->candidates.empty()) recoverViews(view,*surfaces,lens,limit,img,depth,gpu);
        const int missing=fillGaps(img,depth,lens,*surfaces,tiles,limit);
        if (surfaces->version>=41) {
            // Sample the history before the sky pass. A true sky pixel can
            // still override colour in an unmeasured region.
            int paired=0,extended=0;
            const int recovered=missing ? resolveDisocclusions(*surfaces,meshView(view),depth,
                                                                limit,img,&paired,&extended) : 0;
            LOG_INFO_FMT("[Disocclusion] missing={} verified={} paired={} extended={}",
                         missing,recovered,paired,extended);
        }
        renderSky(*surfaces,lens,limit,depth,img);
        if (history) history->resolve(meshView(view),img,depth,limit,pose.frame_id,
                                      int(pose.pose_source),surfaces->version>=41,
                                      gpu && surfaces->version>=45);
        if (!owner.empty()) {
            paintVehicles(*surfaces,lens,owner,limit,depth,img);
            if (surfaces->version>=25) drawInstances(*surfaces,meshView(view),owner,depth,img);
        }
        if (surfaces->version>=59) sceneLight(*surfaces,meshView(view),depth,img);
        cv::Mat soft;
        cv::GaussianBlur(img,soft,{},.002*img.rows);
        cv::addWeighted(img,1.35,soft,-.35,0,img);
    }
    const auto& target=output ? *output : view;
    if (target.height!=view.height) {
        const cv::Size size(target.width,target.height);
        cv::resize(img,img,size,0,0,cv::INTER_LINEAR);
        cv::resize(depth,depth,size,0,0,cv::INTER_NEAREST);
    }
    if (perception) paintPerception(*perception,layers,meshView(target),depth,img);
    if (vehicle) drawVehicle(pose,time < 0 && surfaces && !surfaces->grids.empty() ? -surfaces->plane[2] : 1.84f,
                             Lens(target),{img,depth},asset,wheels,true,body,surfaces?surfaces->ego_light:1.f);
    if (navigation) paintNavigationOverlay(*navigation,pose,target,depth,img,time);
}
} // namespace lidar_core::nodes::view
