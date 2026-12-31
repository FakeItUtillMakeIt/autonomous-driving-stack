#include "raster.h"
#include <cuda_runtime.h>
#include <limits>

namespace lidar_core::nodes::view {
namespace {

template<class T>
struct Buffer {
    T* ptr = nullptr;
    size_t capacity=0;
    Buffer() = default;
    bool resize(size_t count) {
        if (count<=capacity) return true;
        if (ptr) cudaFree(ptr);
        ptr=nullptr;
        capacity=0;
        const size_t wanted=count+count/8;
        if (cudaMalloc(&ptr,wanted*sizeof(T))!=cudaSuccess) return false;
        capacity=wanted;
        return true;
    }
    ~Buffer() { if (ptr) cudaFree(ptr); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

__global__ void initialize(float* depth, int n) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) depth[i] = 1.e30f;
}

// Each 8x8 block owns its colour/depth pixels. The final counter counts
// overflowing tiles, not lost entries. Those tiles use the original kernels.
constexpr int tileSide=8, binSize=256;
struct Footprint { Projected p; float repeated; };

__global__ void binFootprints(const Splat* points,int count,MeshView view,
                              Footprint* visible,int* counts,int* ids,int nx,int tiles) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    Projected p;
    if (!projectSplat(points[i],view,true,p)) {
        visible[i].p.depth=0;
        return;
    }
    const auto& v=points[i];
    const float repeated=v.dense_support>=2 ?
        fminf(1.f,v.dense_support*.25f)*(abs(int(v.nz))>115 ? .25f : 1.f) : 0.f;
    visible[i]={p,repeated};
    for (int y=p.y0/tileSide;y<=p.y1/tileSide;++y)
        for (int x=p.x0/tileSide;x<=p.x1/tileSide;++x) {
            const int t=y*nx+x;
            const int slot=atomicAdd(counts+t,1);
            if (slot<binSize) ids[t*binSize+slot]=i;
            else if (slot==binSize) atomicAdd(counts+tiles,1);
        }
}

__global__ void renderBins(const Footprint* visible,const int* counts,const int* ids,
                           int width,int height,float* depth,float4* sums,float* support) {
    const int tile=blockIdx.y*gridDim.x+blockIdx.x;
    const int count=counts[tile];
    if (!count || count>binSize) return;
    const int lane=threadIdx.x;
    __shared__ int order[binSize];
    __shared__ Footprint data[binSize];
    int length=1;
    while (length<count) length*=2;
    for (int j=lane;j<length;j+=blockDim.x)
        order[j]=j<count?ids[tile*binSize+j]:0x7fffffff;
    __syncthreads();
    // Stable source order makes the final floating-point reduction
    // independent of atomic insertion order, even for equal-depth splats.
    for (int k=2;k<=length;k*=2) for (int gap=k/2;gap;gap/=2) {
        for (int j=lane;j<length/2;j+=blockDim.x) {
            int a=2*j-(j&(gap-1)),b=a+gap;
            const int lo=order[a],hi=order[b];
            if ((a&k)?lo<hi:lo>hi) { order[a]=hi; order[b]=lo; }
        }
        __syncthreads();
    }
    for (int j=lane;j<count;j+=blockDim.x) data[j]=visible[order[j]];
    __syncthreads();
    int x=blockIdx.x*tileSide+lane%tileSide;
    int y=blockIdx.y*tileSide+lane/tileSide;
    if (x>=width || y>=height) return;
    float front=1.e30f,weight=0;
    float4 sum={};
    for (int pass=0;pass!=2;++pass) {
        for (int j=0;j<count;++j) {
            const auto& p=data[j].p;
            if (x<p.x0 || x>p.x1 || y<p.y0 || y>p.y1) continue;
            if (pass && p.depth>front+p.tolerance) continue;
            float d=gaussianDistance(p,x-p.u,y-p.v);
            if (d>p.cutoff) continue;
            if (!pass) front=fminf(front,p.depth);
            else {
                float a=p.opacity*expf(-.5f*d);
                sum.x+=a*p.b; sum.y+=a*p.g; sum.z+=a*p.r; sum.w+=a;
                weight+=a*data[j].repeated;
            }
        }
    }
    const int pixel=y*width+x;
    depth[pixel]=front;
    sums[pixel]=sum;
    support[pixel]=weight;
}

// Positive IEEE float depths are ordered like their unsigned bit patterns.
// The second pass blends only contributors close to the front surface.
template<bool blend>
__global__ void splat(const Splat* points,int count,MeshView view,bool textured,float* depth,float4* sum,float* support,
                      const Footprint* visible,const int* counts,int nx,int tiles) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= count) return;
    Projected p;
    if (visible) {
        if (!counts[tiles] || !visible[i].p.depth) return;
        p=visible[i].p;
    } else if (!projectSplat(points[i],view,textured,p)) return;
    for (int y=p.y0; y<=p.y1; ++y) {
        for (int x=p.x0; x<=p.x1; ++x) {
            if (visible && counts[y/tileSide*nx+x/tileSide]<=binSize) continue;
            const float dx=x-p.u, dy=y-p.v;
            const float d=gaussianDistance(p,dx,dy);
            if (d > p.cutoff) continue;
            const int k=y*view.width+x;
            if constexpr (!blend) {
                atomicMin(reinterpret_cast<unsigned*>(depth+k), __float_as_uint(p.depth));
            } else if (p.depth <= depth[k]+p.tolerance) {
                const float a=p.opacity*expf(-.5f*d);
                atomicAdd(&sum[k].x, a*p.b);
                atomicAdd(&sum[k].y, a*p.g);
                atomicAdd(&sum[k].z, a*p.r);
                atomicAdd(&sum[k].w, a);
                if (textured && points[i].dense_support>=2)
                    atomicAdd(support+k,a*fminf(1.f,points[i].dense_support*.25f)*
                              (abs(int(points[i].nz))>115 ? .25f : 1.f));
            }
        }
    }
}

__global__ void resolve(const float4* sum, int n, uchar3* image) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float4 s=sum[i];
    image[i] = s.w>0 ? make_uchar3(fminf(255,s.x/s.w+.5f),fminf(255,s.y/s.w+.5f),
                                    fminf(255,s.z/s.w+.5f)) : make_uchar3(16,12,12);
}

// Positive depth in the high word makes atomicMin select one complete
// fragment. Keep the colour in the same atomic operation to avoid races.
using Fragment = unsigned long long;
struct Screen { float x,y,z,source_z; uchar4 color; };

__global__ void projectGrid(const GridVertex* vertices, const uchar4* road, int offset,
                            int w, int h, MeshView view, Screen* screen) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=w*h) return;
    const int x=i%w,y=i/w;
    float position[3],source_z;
    uchar4 color;
    if (road) {
        for (int j=0;j<3;++j)
            position[j]=view.road[3*j]*x+view.road[3*j+1]*y+view.road[3*j+2];
        color=road[i];
        source_z=color.w;
    } else {
        const auto& v=vertices[i+offset];
        position[0]=v.x; position[1]=v.y; position[2]=v.z;
        color=make_uchar4(v.b,v.g,v.r,v.pad);
        source_z=v.camera_z;
    }
    float uvz[3]={};
    for (int j=0;j<3;++j) {
        const float value=position[j]-view.eye[j];
        for (int k=0;k<3;++k) uvz[k]+=value*view.axes[k*3+j];
    }
    const float z=uvz[2];
    auto& p=screen[i+offset];
    if (!(source_z>0 && z>.1f && z<=view.far_plane)) { p={}; return; }
    const float lateral=(x+.5f)/w-.5f;
    p={(view.width-1)*.5f+uvz[0]*view.focal/z,(view.height-1)*.5f-uvz[1]*view.focal/z,
       z*(road ? .995f : 1.f+.006f*lateral*lateral),source_z,color};
}

__device__ unsigned channel(float x) {
    return __float2uint_rn(fminf(255.f,fmaxf(0.f,x)));
}

__global__ void triangles(const Screen* screen,int w,int h,int count,bool road,
                          MeshView view, Fragment* fragments, bool reality=false, const unsigned char* pixels=nullptr) {
    const int id=blockIdx.x*blockDim.x+threadIdx.x;
    const int i=id/2;
    if (i>=count || i%w==0 || (i/w)%h==0) return;
    const bool flip=!road && flipDiagonal(screen[i-w-1].source_z,screen[i-w].source_z,
                                          screen[i-1].source_z,screen[i].source_z);
    const auto a=screen[flip?i-w:i-w-1], c=screen[flip?i-1:i];
    const auto b=screen[flip?((id&1)?i:i-w-1):((id&1)?i-1:i-w)];
    if (!a.z || !b.z || !c.z) return;
    if (!road) {
        const float nearest=fminf(a.source_z,fminf(b.source_z,c.source_z));
        if (fmaxf(a.source_z,fmaxf(b.source_z,c.source_z))>
            nearest*(nearest>20.f?1.2f:1.085f)) return;
        const float span=fmaxf(12.f,view.focal*.02f);
        if (w>64 && (stretched(a.x,b.x,c.x,span) || stretched(a.y,b.y,c.y,span))) return;
    }
    if (reality && !road && w>64) {
        const float dx=fmaxf(a.x,fmaxf(b.x,c.x))-fminf(a.x,fminf(b.x,c.x));
        const float dy=fmaxf(a.y,fmaxf(b.y,c.y))-fminf(a.y,fminf(b.y,c.y));
        if (badBridge(fminf(a.source_z,fminf(b.source_z,c.source_z)),
                      fmaxf(a.source_z,fmaxf(b.source_z,c.source_z)),fmaxf(dx,dy),view.focal,
                      a.color.w,b.color.w,c.color.w)) return;
    }
    const int left=__float2int_ru(fmaxf(0,fminf(a.x,fminf(b.x,c.x))));
    const int top=__float2int_ru(fmaxf(0,fminf(a.y,fminf(b.y,c.y))));
    const int right=__float2int_rd(fminf(view.width-1,fmaxf(a.x,fmaxf(b.x,c.x))));
    const int bottom=__float2int_rd(fminf(view.height-1,fmaxf(a.y,fmaxf(b.y,c.y))));
    if (left>right || top>bottom) return;
    const float bx=b.x-a.x,by=b.y-a.y,cx=c.x-a.x,cy=c.y-a.y;
    const float det=bx*cy-by*cx;
    if (fabsf(det)<1.e-5f) return;
    unsigned quality=0;
    if (reality && !road) {
        fragments+=(i/(w*h))*view.width*view.height;
        quality=channel(255.f*lensWeight(i%w,w))<<24;
    }
    for (int y=top;y<=bottom;++y) for (int x=left;x<=right;++x) {
        const float u=((x-a.x)*cy-(y-a.y)*cx)/det;
        const float v=((y-a.y)*bx-(x-a.x)*by)/det;
        if (u<-.0001f || v<-.0001f || u+v>1.0001f) continue;
        const float wa=(1-u-v)/a.z,wb=u/b.z,wc=v/c.z;
        const float z=1/(wa+wb+wc);
        unsigned rgb;
        if (pixels) {
            const int ia=flip?i-w:i-w-1, ib=flip?((id&1)?i:i-w-1):((id&1)?i-1:i-w), ic=flip?i-1:i;
            const float l=wa*a.source_z,m=wb*b.source_z,n=wc*c.source_z;
            const float scale=4.f/(l+m+n);
            float tx=1.5f+scale*(l*(ia%w)+m*(ib%w)+n*(ic%w));
            float ty=1.5f+scale*(l*(ia/w%h)+m*(ib/w%h)+n*(ic/w%h));
            rgb=sampleSource(pixels+size_t(i/(w*h))*w*h*48,w*4,h*4,tx,ty);
        } else rgb=channel((a.color.x*wa+b.color.x*wb+c.color.x*wc)*z) |
            (channel((a.color.y*wa+b.color.y*wb+c.color.y*wc)*z)<<8) |
            (channel((a.color.z*wa+b.color.z*wb+c.color.z*wc)*z)<<16);
        atomicMin(fragments+y*view.width+x,(Fragment(__float_as_uint(z))<<32)|quality|rgb);
    }
}

// Resolve each camera independently first. Only fragments on the nearest
// surface may blend. A foreground silhouette must never borrow background colour.
__global__ void fuseCameras(Fragment* layers,int n,int cameras) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    Fragment best=~Fragment(0);
    for (int k=0;k<cameras;++k) {
        const Fragment f=layers[k*n+i];
        if (f<best) best=f;
    }
    if (best==~Fragment(0)) return;
    const float nearest=__uint_as_float(unsigned(best>>32));
    float b=0,g=0,r=0,weight=0;
    for (int k=0;k<cameras;++k) {
        const Fragment f=layers[k*n+i];
        if (f==~Fragment(0)) continue;
        const float w=surfaceWeight(__uint_as_float(unsigned(f>>32)),nearest,float((f>>24)&255));
        b+=(f&255)*w; g+=((f>>8)&255)*w; r+=((f>>16)&255)*w; weight+=w;
    }
    if (weight>0)
        layers[i]=(best&0xffffffff00000000ULL)|channel(b/weight)|
                  (channel(g/weight)<<8)|(channel(r/weight)<<16);
}

__global__ void overlay(const Fragment* fragments,int n,float* front,uchar3* image,
                        unsigned char* from_map,const float4* sum,const float* support) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    const Fragment f=fragments[i];
    const float z=__uint_as_float(unsigned(f>>32));
    const bool visible=z<front[i]*1.65f+.45f;
    from_map[i]=visible ? 0 : 255;
    if (visible) {
        uchar3 tex=make_uchar3(f,f>>8,f>>16);
        // Repeated observations dominate only on depth-consistent surfaces.
        // Across silhouettes or inconsistent colours retain the camera texture.
        if (support[i]>.15f && fabsf(front[i]-z)<.12f+.012f*z) {
            const auto map=image[i];
            float diff=fmaxf(fabsf(float(map.x)-tex.x),fmaxf(fabsf(float(map.y)-tex.y),fabsf(float(map.z)-tex.z)));
            float weight=fminf(.78f,support[i]/fmaxf(1.f,sum[i].w));
            weight*=fminf(1.f,fmaxf(0.f,(60.f-diff)/28.f));
            tex=make_uchar3(channel(tex.x+weight*(map.x-tex.x)),channel(tex.y+weight*(map.y-tex.y)),
                            channel(tex.z+weight*(map.z-tex.z)));
        }
        front[i]=z;
        image[i]=tex;
    }
}

// Each render thread owns its buffers. Only world geometry survives a change
// of viewpoint. Projected coordinates and visibility are recomputed every tick.
struct Workspace {
    cudaStream_t stream=nullptr;
    std::uint64_t cached_id=0;
    Buffer<Splat> src;
    Buffer<float4> sum;
    Buffer<float> depth,support;
    Buffer<uchar3> image;
    Buffer<GridVertex> vertices;
    Buffer<uchar4> road;
    Buffer<Screen> screen;
    Buffer<Fragment> pixels;
    Buffer<unsigned char> mask,source;

    Buffer<Footprint> projected;
    Buffer<int> bins,ids;
    cudaEvent_t events[5]{};

    ~Workspace() {
        for (auto e:events) if (e) cudaEventDestroy(e);
        if (stream) cudaStreamDestroy(stream);
    }

    bool mark(int i) {
        auto& event=events[i];
        if (!event && cudaEventCreate(&event)!=cudaSuccess) return false;
        return cudaEventRecord(event,stream)==cudaSuccess;
    }

    bool timings(RasterTimings& stats,bool resident=false) {
        return cudaEventElapsedTime(&stats.gaussian_ms,events[0],events[1])==cudaSuccess &&
               cudaEventElapsedTime(&stats.texture_ms,events[1],events[2])==cudaSuccess &&
               cudaEventElapsedTime(&stats.download_ms,events[resident?4:2],events[3])==cudaSuccess;
    }

    bool drawTexture(const MeshView& view,const TextureInput& t,bool upload) {
        const int n=view.width*view.height;
        const int area=t.width*t.height,count=area*t.cameras,road_count=t.road_width*t.road_height;
        const size_t pixels_count=size_t(n)*(t.reality?t.cameras:1);
        if (count<=0 || !vertices.resize(count) || !screen.resize(max(count,road_count)) ||
            !pixels.resize(pixels_count) || !mask.resize(n) || !road.resize(road_count) ||
            cudaMemsetAsync(pixels.ptr,0xff,pixels_count*sizeof(Fragment),stream)!=cudaSuccess) return false;
        if (t.pixels && !source.resize(size_t(count)*48)) return false;
        for (int k=0;k<t.cameras;++k) {
            if (t.pixels && upload && cudaMemcpyAsync(source.ptr+size_t(k)*area*48,t.pixels[k],
                    size_t(area)*48,cudaMemcpyHostToDevice,stream)!=cudaSuccess) return false;
            if (upload && cudaMemcpyAsync(vertices.ptr+k*area,t.grids[k],area*sizeof(GridVertex),
                                           cudaMemcpyHostToDevice,stream)!=cudaSuccess) return false;
            projectGrid<<<(area+255)/256,256,0,stream>>>(vertices.ptr,nullptr,k*area,t.width,t.height,
                                                       view,screen.ptr);
        }
        triangles<<<(2*count+127)/128,128,0,stream>>>(screen.ptr,t.width,t.height,count,false,
                                                      view,pixels.ptr,t.reality,t.pixels?source.ptr:nullptr);
        if (t.reality)
            fuseCameras<<<(n+255)/256,256,0,stream>>>(pixels.ptr,n,t.cameras);
        if (road_count) {
            if (upload && cudaMemcpyAsync(road.ptr,t.road,road_count*sizeof(uchar4),
                                           cudaMemcpyHostToDevice,stream)!=cudaSuccess) return false;
            projectGrid<<<(road_count+255)/256,256,0,stream>>>(nullptr,road.ptr,0,t.road_width,
                                                               t.road_height,view,screen.ptr);
            triangles<<<(2*road_count+127)/128,128,0,stream>>>(screen.ptr,t.road_width,t.road_height,
                                                               road_count,true,view,pixels.ptr);
        }
        overlay<<<(n+255)/256,256,0,stream>>>(pixels.ptr,n,depth.ptr,image.ptr,mask.ptr,sum.ptr,support.ptr);
        return cudaGetLastError()==cudaSuccess;
    }

    bool draw(const Splat* points,size_t count,const MeshView& view,const TextureInput* texture,
              bool upload,unsigned char* bgr,float* depth_out,unsigned char* from_map) {
        const int n=view.width*view.height;
        auto* stats=texture ? texture->timings : nullptr;
        if (stats) {
            *stats={};
            if (!mark(0)) return false;
        }
        const int nx=(view.width+tileSide-1)/tileSide, ny=(view.height+tileSide-1)/tileSide;
        const int tiles=nx*ny;
        // Guard the resident scratch budget, including Buffer growth slack.
        bool tiled=texture && texture->tiled && count && count<=1000000 && tiles>0 && tiles<=32768;
        if (tiled && (!projected.resize(count) || !bins.resize(tiles+1) || !ids.resize(size_t(tiles)*binSize))) {
            if (cudaGetLastError()!=cudaErrorMemoryAllocation) return false;
            tiled=false;
        }
        if (!src.resize(count) || !sum.resize(n) || !depth.resize(n) || !image.resize(n) ||
            cudaMemsetAsync(sum.ptr,0,n*sizeof(float4),stream)!=cudaSuccess) return false;
        if (texture && (!support.resize(n) ||
            cudaMemsetAsync(support.ptr,0,n*sizeof(float),stream)!=cudaSuccess)) return false;
        initialize<<<(n+255)/256,256,0,stream>>>(depth.ptr,n);
        if (count) {
            if (upload && cudaMemcpyAsync(src.ptr,points,sizeof(Splat)*count,cudaMemcpyHostToDevice,
                                          stream)!=cudaSuccess) return false;
            if (tiled) {
                if (cudaMemsetAsync(bins.ptr,0,(tiles+1)*sizeof(int),stream)!=cudaSuccess) return false;
                binFootprints<<<(count+127)/128,128,0,stream>>>(src.ptr,count,view,
                    projected.ptr,bins.ptr,ids.ptr,nx,tiles);
                renderBins<<<dim3(nx,ny),tileSide*tileSide,0,stream>>>(projected.ptr,bins.ptr,ids.ptr,
                    view.width,view.height,depth.ptr,sum.ptr,support.ptr);
            }
            // A grid-wide counter lets these kernels exit on device if no
            // bin overflowed. Only overflowing pixels use atomic blending.
            splat<false><<<(count+127)/128,128,0,stream>>>(src.ptr,count,view,texture!=nullptr,
                                                           depth.ptr,sum.ptr,support.ptr,
                                                           tiled?projected.ptr:nullptr,bins.ptr,nx,tiles);
            splat<true><<<(count+127)/128,128,0,stream>>>(src.ptr,count,view,texture!=nullptr,
                                                          depth.ptr,sum.ptr,support.ptr,
                                                          tiled?projected.ptr:nullptr,bins.ptr,nx,tiles);
        }
        resolve<<<(n+255)/256,256,0,stream>>>(sum.ptr,n,image.ptr);
        if (cudaGetLastError()!=cudaSuccess) return false;
        if (stats && !mark(1)) return false;
        if (texture && !drawTexture(view,*texture,upload)) return false;
        if (stats) {
            if (!mark(2)) return false;
            stats->tiled=tiled;
            if (tiled && cudaMemcpyAsync(&stats->overflow_tiles,bins.ptr+tiles,sizeof(int),
                                         cudaMemcpyDeviceToHost,stream)!=cudaSuccess) return false;
        }
        if (!bgr) return true;
        if (texture && from_map && cudaMemcpyAsync(from_map,mask.ptr,n,cudaMemcpyDeviceToHost,stream)!=cudaSuccess)
            return false;
        return (!depth_out || cudaMemcpyAsync(depth_out,depth.ptr,n*sizeof(float),
                                              cudaMemcpyDeviceToHost,stream)==cudaSuccess) &&
               cudaMemcpyAsync(bgr,image.ptr,n*sizeof(uchar3),cudaMemcpyDeviceToHost,stream)==cudaSuccess &&
               (!stats || mark(3));
    }
};

// Two device-resident histories per display stream. host images may be
// released immediately after run() returns. Never share history with a
// recording camera, even when both render on the same thread.
__global__ void resolveTemporal(TemporalWarp warp, int w, int h, bool blend, bool change,
        const uchar3* previous, const float* oldDepth, uchar3* image, float* depth,
        const float* mask,bool stable=false) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=w*h) return;
    if (mask && mask[i]<1.e20f) { depth[i]=1.e30f; return; }
    const float d=depth[i];
    if (!blend || !(d>1 && d<60)) return;
    const int x=i%w,y=i/w;
    float p[3];
    for (int k=0;k<3;++k)
        p[k]=warp.t[k]+(warp.first[k]+y*warp.dy[k]+x*warp.dx[k])*d;
    if (!(p[2]>=1)) return;
    const float scale=warp.focal/p[2];
    const int u=__float2int_rn((w-1)*.5f+scale*p[0]);
    const int v=__float2int_rn((h-1)*.5f-scale*p[1]);
    if (unsigned(u)>=unsigned(w) || unsigned(v)>=unsigned(h)) return;
    const int j=v*w+u;
    const float z=oldDepth[j];
    const float gap=fabsf(z-p[2]);
    if (!(gap<=(stable?.16f+.045f*d:.07f+.012f*d))) return;
    const auto a=image[i],b=previous[j];
    const float db=b.x-a.x,dg=b.y-a.y,dr=b.z-a.z;
    const float delta=db*db+dg*dg+dr*dr;
    float weight=.40f*fmaxf(0.f,1-delta/3800.f);
    if (change && u>0 && v>0 && u+1<w && v+1<h) {
        const float band=.12f+.02f*d;
        bool flat=fabsf(oldDepth[j-w]-z)<band && fabsf(oldDepth[j+w]-z)<band &&
                  fabsf(oldDepth[j-1]-z)<band && fabsf(oldDepth[j+1]-z)<band;
        if (stable) {
            // Suppress fine texture shimmer on depth-consistent surfaces.
            // A large residual at a silhouette is more likely disocclusion.
            const float threshold=flat?31000.f:9800.f;
            const float reliable=fminf(1.f,1.6f-gap/(.16f+.045f*d));
            weight=(flat?.8f:.53f)*reliable*fmaxf(0.f,1-delta/threshold);
        } else weight=flat ? .55f*fmaxf(0.f,1-delta/5100.f) : weight*.5f;
    }
    if (weight>0)
        image[i]=make_uchar3(__float2int_rn(a.x+weight*db),__float2int_rn(a.y+weight*dg),
                             __float2int_rn(a.z+weight*dr));
}

// One block per face. A packed depth/colour update is race-free even for
// the narrow strips that form the running lights and the wheel spokes.
__global__ void vehicleFaces(const VehicleFace* faces,int width,int height,Fragment* surface) {
    const auto& face=faces[blockIdx.x];
    const auto a=face.a,b=face.b,c=face.c;
    if(!(a.z>0 && b.z>0 && c.z>0)) return;
    const int left=__float2int_ru(fmaxf(0,fminf(a.x,fminf(b.x,c.x))));
    const int top=__float2int_ru(fmaxf(0,fminf(a.y,fminf(b.y,c.y))));
    const int right=__float2int_rd(fminf(width-1,fmaxf(a.x,fmaxf(b.x,c.x))));
    const int bottom=__float2int_rd(fminf(height-1,fmaxf(a.y,fmaxf(b.y,c.y))));
    if(left>right || top>bottom) return;
    const float bx=b.x-a.x,by=b.y-a.y,cx=c.x-a.x,cy=c.y-a.y;
    const float det=bx*cy-by*cx;
    if(!(fabsf(det)>1.e-5f)) return;
    const int w=right-left+1;
    for(int i=threadIdx.x;i<w*(bottom-top+1);i+=blockDim.x) {
        const int x=left+i%w,y=top+i/w;
        const float u=((x-a.x)*cy-(y-a.y)*cx)/det;
        const float v=((y-a.y)*bx-(x-a.x)*by)/det;
        if(u<-.0001f || v<-.0001f || u+v>1.0001f) continue;
        const float wa=(1-u-v)/a.z,wb=u/b.z,wc=v/c.z;
        const float z=1/(wa+wb+wc);
        const unsigned color=channel((a.b*wa+b.b*wb+c.b*wc)*z) |
            (channel((a.g*wa+b.g*wb+c.g*wc)*z)<<8) | (channel((a.r*wa+b.r*wb+c.r*wc)*z)<<16);
        atomicMin(surface+y*width+x,(Fragment(__float_as_uint(z))<<32)|color);
    }
}

__global__ void resolveVehicle(const Fragment* surface,int w,int n,uchar3* rgb,float* depth,
                               unsigned char* coverage) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    constexpr int s=VehicleDevice::scale;
    const int x=s*(i%w),y=s*(i/w);
    unsigned b=0,g=0,r=0,count=0;
    float front=1.e30f;
    #pragma unroll
    for(int k=0;k<s*s;++k) {
        const Fragment f=surface[(y+k/s)*w*s+x+k%s];
        if(f==~Fragment(0)) continue;
        front=fminf(front,__uint_as_float(unsigned(f>>32)));
        ++count;
        b+=f&255; g+=(f>>8)&255; r+=(f>>16)&255;
    }
    depth[i]=front;
    coverage[i]=count;
    const float mean=1.f/max(1u,count);
    rgb[i]=make_uchar3(channel(b*mean),channel(g*mean),channel(r*mean));
}

class CudaVehicle final:public VehicleDevice {
    Buffer<VehicleFace> faces;
    Buffer<Fragment> surface;
    Buffer<uchar3> pixels;
    Buffer<float> depth;
    Buffer<unsigned char> coverage;
    cudaStream_t stream=nullptr;
public:
    ~CudaVehicle() override { if(stream) cudaStreamDestroy(stream); }
    bool render(const VehicleFace* src,size_t count,int w,int h,
                unsigned char* bgr,float* z,unsigned char* alpha) override {
        if(!count || count>1000000 || w<1 || h<1 || size_t(w)*h>500000 || !src || !bgr || !z || !alpha)
            return false;
        const int n=w*h;
        if(!stream && cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)!=cudaSuccess) return false;
        if(!faces.resize(count) || !surface.resize(n*samples) || !pixels.resize(n) ||
           !depth.resize(n) || !coverage.resize(n)) return false;
        if(cudaMemcpyAsync(faces.ptr,src,count*sizeof(VehicleFace),cudaMemcpyHostToDevice,stream)!=cudaSuccess)
            return false;
        bool ok=cudaMemsetAsync(surface.ptr,255,n*samples*sizeof(Fragment),stream)==cudaSuccess;
        if(ok) {
            vehicleFaces<<<count,128,0,stream>>>(faces.ptr,w*scale,h*scale,surface.ptr);
            resolveVehicle<<<(n+255)/256,256,0,stream>>>(surface.ptr,w,n,pixels.ptr,depth.ptr,coverage.ptr);
            ok=cudaGetLastError()==cudaSuccess &&
               cudaMemcpyAsync(bgr,pixels.ptr,n*sizeof(uchar3),cudaMemcpyDeviceToHost,stream)==cudaSuccess &&
               cudaMemcpyAsync(z,depth.ptr,n*sizeof(float),cudaMemcpyDeviceToHost,stream)==cudaSuccess &&
               cudaMemcpyAsync(alpha,coverage.ptr,n,cudaMemcpyDeviceToHost,stream)==cudaSuccess;
        }
        return cudaStreamSynchronize(stream)==cudaSuccess && ok;
    }
};

class CudaHistory final:public TemporalDevice {
    Buffer<uchar3> rgb[2];
    Buffer<float> z[2],mask;
    int prev=0;
    cudaStream_t stream=nullptr;
public:
    ~CudaHistory() override { if (stream) cudaStreamDestroy(stream); }
    bool run(int w,int h,const TemporalWarp& warp,bool blend,bool change,
             unsigned char* image,const float* depth,const float* limit) override {
        const size_t n=size_t(w)*h;
        const int next=1-prev;
        if (!stream && cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)!=cudaSuccess)
            return false;
        if (!rgb[next].resize(n) || !z[next].resize(n) || (limit && !mask.resize(n))) return false;
        auto copy=[&](void* dst,const void* src,size_t bytes,cudaMemcpyKind direction) {
            return cudaMemcpyAsync(dst,src,bytes,direction,stream)==cudaSuccess;
        };
        bool ok=copy(rgb[next].ptr,image,n*sizeof(uchar3),cudaMemcpyHostToDevice) &&
                copy(z[next].ptr,depth,n*sizeof(float),cudaMemcpyHostToDevice) &&
                (!limit || copy(mask.ptr,limit,n*sizeof(float),cudaMemcpyHostToDevice));
        if (ok) {
            resolveTemporal<<<(n+255)/256,256,0,stream>>>(warp,w,h,blend,change,rgb[prev].ptr,
                z[prev].ptr,rgb[next].ptr,z[next].ptr,limit?mask.ptr:nullptr);
            ok=cudaGetLastError()==cudaSuccess &&
                (!blend || copy(image,rgb[next].ptr,n*sizeof(uchar3),cudaMemcpyDeviceToHost));
        }
        if (cudaStreamSynchronize(stream)!=cudaSuccess || !ok) return false;
        prev=next;
        return true;
    }
};

#include "resident_display.cuh"

} // namespace

std::shared_ptr<DisplayDevice> makeDisplayDevice() {
    return std::make_shared<ResidentDisplay>();
}

std::shared_ptr<TemporalDevice> makeTemporalDevice() {
    return std::make_shared<CudaHistory>();
}

std::shared_ptr<VehicleDevice> makeVehicleDevice() {
    return std::make_shared<CudaVehicle>();
}

bool prepareCuda() {
    // Trigger lazy context creation and PTX compilation before replay starts.
    cudaFuncAttributes attrs;
    return cudaFuncGetAttributes(&attrs,triangles)==cudaSuccess &&
           cudaFuncGetAttributes(&attrs,splat<true>)==cudaSuccess;
}

bool cudaAvailable() {
    int n=0;
    return cudaGetDeviceCount(&n)==cudaSuccess && n>0;
}

bool rasterCuda(const Splat* points,size_t count,const MeshView& view,const TextureInput* texture,
                std::uint64_t upload_id,unsigned char* bgr,float* depth_out,unsigned char* from_map) {
    if (count>10000000 || (count && !points) || !bgr || (texture && !texture->historical && !from_map)) return false;
    static thread_local Workspace live,history;
    auto& gpu=texture && texture->historical ? history : live;
    if (!gpu.stream && cudaStreamCreateWithFlags(&gpu.stream,cudaStreamNonBlocking)!=cudaSuccess)
        return false;
    const bool upload=!upload_id || upload_id!=gpu.cached_id;
    gpu.cached_id=0;
    const bool ok=gpu.draw(points,count,view,texture,upload,bgr,depth_out,from_map);
    // Drain pending host transfers on error, too, before callers release their images.
    if (cudaStreamSynchronize(gpu.stream)!=cudaSuccess || !ok) return false;
    if (texture && texture->timings && !gpu.timings(*texture->timings)) return false;
    gpu.cached_id=upload_id;
    return true;
}

} // namespace lidar_core::nodes::view
