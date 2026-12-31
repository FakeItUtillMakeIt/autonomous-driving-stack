#include "native_scene.h"
#include <cuda_runtime.h>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace lidar_core::nodes::view {
namespace {
constexpr int tile=16;
struct Geometry { float x,y,z,xx,xy,xz,yy,yz,zz,opacity; };
struct Pose { float x,y,z,w,i,j,k; };
struct Footprint { float u,v,z,xx,xy,yy,opacity; float3 rgb; };
struct MixedPixel { uchar4 front; float staticDepth; };
struct Road {
    const uchar4* texels;
    int width,height;
    float inverse[9];
};
struct Bounds { int left,top,right,bottom; };
static_assert(sizeof(Geometry)==40 && sizeof(Pose)==28 && sizeof(float3)==12);

__device__ float bilinear(const Geometry& g,float3 a,float3 b) {
    return a.x*(g.xx*b.x+g.xy*b.y+g.xz*b.z)+a.y*(g.xy*b.x+g.yy*b.y+g.yz*b.z)
        +a.z*(g.xz*b.x+g.yz*b.y+g.zz*b.z);
}

__device__ float3 color(const float3* sh,int n,float x,float y,float z) {
    const float inv=rsqrtf(x*x+y*y+z*z);
    x*=inv; y*=inv; z*=inv;
    const float basis[]={
        .28209479f,-.48860251f*y,.48860251f*z,-.48860251f*x,
        1.09254843f*x*y,-1.09254843f*y*z,.31539157f*(3*z*z-1),
        -1.09254843f*x*z,.54627422f*(x*x-y*y),
        -.59004359f*y*(3*x*x-y*y),2.89061144f*x*y*z,-.45704580f*y*(5*z*z-1),
        .37317633f*z*(5*z*z-3),-.45704580f*x*(5*z*z-1),
        1.44530572f*z*(x*x-y*y),-.59004359f*x*(x*x-3*y*y)};
    float3 rgb={.5f,.5f,.5f};
    #pragma unroll
    for(int i=0;i<16;++i) if(i<n) {
        rgb.x+=sh[i].x*basis[i]; rgb.y+=sh[i].y*basis[i]; rgb.z+=sh[i].z*basis[i];
    }
    return {fmaxf(rgb.x,0.f),fmaxf(rgb.y,0.f),fmaxf(rgb.z,0.f)};
}

__device__ float3 rotated(const Pose& p,float3 v,float direction=1.f) {
    const float a=2*(p.j*v.z-p.k*v.y),b=2*(p.k*v.x-p.i*v.z),c=2*(p.i*v.y-p.j*v.x);
    const float w=direction*p.w;
    return {v.x+w*a+p.j*c-p.k*b,v.y+w*b+p.k*a-p.i*c,v.z+w*c+p.i*b-p.j*a};
}

// Pull the two rows of the pinhole Jacobian into the instance's local frame.
__device__ float3 jacobian(const float* axis,const float* forward,float ratio,float scale,Pose p) {
    return rotated(p,{(axis[0]-ratio*forward[0])*scale,(axis[1]-ratio*forward[1])*scale,
                      (axis[2]-ratio*forward[2])*scale},-1.f);
}

__device__ Pose blendPose(Pose p,Pose q,float fraction) {
    const float dot=p.w*q.w+p.i*q.i+p.j*q.j+p.k*q.k;
    // Exclude missing observations and jumps exceeding 60 degrees.
    if (fabsf(dot)>.8660254f) {
        p.x+=fraction*(q.x-p.x);
        p.y+=fraction*(q.y-p.y);
        p.z+=fraction*(q.z-p.z);
        const float f=copysignf(fraction,dot);
        p.w=(1-fraction)*p.w+f*q.w;
        p.i=(1-fraction)*p.i+f*q.i;
        p.j=(1-fraction)*p.j+f*q.j;
        p.k=(1-fraction)*p.k+f*q.k;
        const float scale=rsqrtf(p.w*p.w+p.i*p.i+p.j*p.j+p.k*p.k);
        p.w*=scale; p.i*=scale; p.j*=scale; p.k*=scale;
    }
    return p;
}

#include "native_texture.cuh"

struct Articulation {
    const unsigned* indices;
    const char3* from;
    const char3* to;
};

// Only the opt-in external camera clips nearby walls, branches or posts.
// Apply the same fade to both static sources before sorting. Actors keep
// their actual visibility at all distances, including during an overtake.
__device__ float staticVisibility(float z,float clearance) {
    if(z>=clearance) return 1;
    const float f=sat(1.f+(z-clearance)/1.25f);
    return f*f*(3-2*f);
}

__global__ void project(MeshView m,int count,const Geometry* geometry,const unsigned* ids,
                        const Pose* poses,const Pose* adjacent,float fraction,
                        const float3* sh,int coeffs,Footprint* screen,
                        Bounds* bins,uint64_t* counts,bool adaptive,Articulation motion,bool lod,
                        float staticDelta,float clearance) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    counts[i]=0;
    Pose p=poses[ids[i]];
    if(p.w==0 && p.i==0 && p.j==0 && p.k==0) return;
    if (adjacent && ids[i]) p=blendPose(p,adjacent[ids[i]],fraction);
    if (!ids[i]) p.z+=staticDelta;
    Geometry g=geometry[i];
    if(ids[i] && motion.indices && motion.indices[i]!=~0u) {
        const unsigned j=motion.indices[i];
        const auto a=motion.from[j],b=motion.to[j];
        g.x+=(a.x+fraction*(b.x-a.x))*.0025f;
        g.y+=(a.y+fraction*(b.y-a.y))*.0025f;
        g.z+=(a.z+fraction*(b.z-a.z))*.0025f;
    }
    const float3 center=rotated(p,{g.x,g.y,g.z});
    const float x=p.x+center.x-m.eye[0], y=p.y+center.y-m.eye[1], z=p.z+center.z-m.eye[2];
    const auto* a=m.axes;
    const float d=x*a[6]+y*a[7]+z*a[8];
    if(!ids[i] && d<clearance) g.opacity*=staticVisibility(d,clearance);
    if(!(d>.4f && d<m.far_plane) || g.opacity<1.f/255) return;
    const float sx=(x*a[0]+y*a[1]+z*a[2])/d, sy=(x*a[3]+y*a[4]+z*a[5])/d;
    const float u=m.width*.5f+m.focal*sx,v=m.height*.5f-m.focal*sy;
    const float lx=.65f*m.width/m.focal,ly=.65f*m.height/m.focal;
    const auto du=jacobian(a,a+6,fminf(lx,fmaxf(-lx,sx)),m.focal/d,p);
    const auto dv=jacobian(a+3,a+6,fminf(ly,fmaxf(-ly,sy)),-m.focal/d,p);
    const float xx=bilinear(g,du,du)+.3f,xy=bilinear(g,du,dv),yy=bilinear(g,dv,dv)+.3f;
    const float det=xx*yy-xy*xy;
    if(!(det>0) || !isfinite(det)) return;
    float opacity=g.opacity;
    // Aligned maps can extend beyond the 65 m fitting window. Fade the
    // distant layer over the last few metres to avoid a hard skyline cut.
    if(m.far_plane>65.f && d>65.f) {
        opacity*=sat((m.far_plane-d)/fminf(16.f,m.far_plane-65.f));
        if(opacity<1.f/255) return;
    }
    if (adaptive) {
        // The training raster already adds a 0.3 px² filter. Compensate for
        // its enlarged area on subpixel splats, retaining a floor for thin edges.
        const float area=fmaxf(0,(xx-.3f)*(yy-.3f)-xy*xy);
        const float coverage=sqrtf(area/det);
        opacity*=.65f+.35f*coverage;
        // Drop weak, subpixel contributions before expanding the tile list.
        if(opacity<(1+2*sat(1-area*4))/255.f) return;
    }
    // Evaluate lower-order SH and drop weak subpixel splats only in distant static pages.
    const bool coarse=lod && !ids[i] && d>38 && xx+yy<4;
    if(coarse && opacity<.08f) return;
    const float extent=fminf(3.33f,sqrtf(2*logf(255*opacity)));
    const float rx=ceilf(extent*sqrtf(xx)),ry=ceilf(extent*sqrtf(yy));
    if(!(u+rx>0 && v+ry>0 && u-rx<m.width && v-ry<m.height)) return;
    const Bounds b={int(fmaxf(0,u-rx)/tile),int(fmaxf(0,v-ry)/tile),
                    int(ceilf(fminf(m.width,u+rx)/tile)),int(ceilf(fminf(m.height,v+ry)/tile))};
    bins[i]=b;
    counts[i]=(b.right-b.left)*(b.bottom-b.top);
    screen[i]={u,v,d,yy/det,-xy/det,xx/det,opacity,color(sh+i*coeffs,coarse ? 4 : coeffs,x,y,z)};
}

// Online RGB-D and rolling-map samples participate in the same depth sort as RVGS.
__global__ void projectObserved(MeshView m,unsigned n,unsigned movers,const Splat* points,
                                Footprint* screen,Bounds* bins,uint64_t* counts,float clearance) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    counts[i]=0;
    Projected p;
    if(!projectSplat(points[i],m,true,p)) return;
    if(i>=movers && p.depth<clearance) {
        p.opacity*=staticVisibility(p.depth,clearance);
        if(p.opacity<1.f/255) return;
    }
    const Bounds b={p.x0/tile,p.y0/tile,p.x1/tile+1,p.y1/tile+1};
    bins[i]=b;
    counts[i]=(b.right-b.left)*(b.bottom-b.top);
    screen[i]={p.u+.5f,p.v+.5f,p.depth,p.xx,p.xy,p.yy,i<movers ? p.opacity : .48f*p.opacity,
               {p.r/255.f,p.g/255.f,p.b/255.f}};
}

// Sorting the combined tile/depth key puts each tile in front-to-back order.
__global__ void emit(int count,int cols,const Footprint* screen,const Bounds* bins,
                     const uint64_t* ends,uint64_t* keys,unsigned* indices) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    unsigned pos=i ? ends[i-1] : 0;
    if(pos==ends[i]) return;
    const auto b=bins[i];
    for(int y=b.top;y<b.bottom;++y) for(int x=b.left;x<b.right;++x) {
        keys[pos]=(uint64_t(y*cols+x)<<32)|__float_as_uint(screen[i].z);
        indices[pos++]=i;
    }
}

__global__ void ranges(int n,const uint64_t* keys,int2* spans) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    const unsigned t=keys[i]>>32;
    if(!i || (keys[i-1]>>32)!=t) spans[t].x=i;
    if(i+1==n || (keys[i+1]>>32)!=t) spans[t].y=i+1;
}

__device__ unsigned char channel(float sum,float transmission,unsigned char bg) {
    return (unsigned char)fminf(255.f,255.f*sum+transmission*bg+.5f);
}

// Reproject measured, depth-checked camera colours onto the fitted road.
// The RVGS z buffer and visibility remain authoritative for every overlay.
__device__ uchar3 roadColor(Road road,float x,float y,float depth,uchar3 rgb) {
    const float* a=road.inverse;
    const float iz=a[6]*x+a[7]*y+a[8];
    const float error=fabsf(1-depth*iz);
    if (!(iz>0 && error<.055f)) return rgb;
    const float u=(a[0]*x+a[1]*y+a[2])/iz,v=(a[3]*x+a[4]*y+a[5])/iz;
    const float border=fminf(fminf(u,road.width-1-u),fminf(v,road.height-1-v));
    if (!(border>0)) return rgb;
    const int i=int(v)*road.width+int(u);
    const uchar4* p=road.texels+i;
    const float dx=u-int(u),dy=v-int(v);
    float r=0,g=0,b=0,mass=0;
    #pragma unroll
    for(int k=0;k<4;k++) {
        const uchar4 t=p[(k&1)+(k>>1)*road.width];
        if(!t.w) continue;
        const float w=(k&1 ? dx : 1-dx)*(k&2 ? dy : 1-dy);
        b+=w*t.x; g+=w*t.y; r+=w*t.z; mass+=w;
    }
    const float w=.78f*fminf(1.f,border/32.f)*fminf(1.f,(.055f-error)/.035f);
    return make_uchar3(rgb.x+w*(b-mass*rgb.x)+.5f,rgb.y+w*(g-mass*rgb.y)+.5f,
                       rgb.z+w*(r-mass*rgb.z)+.5f);
}

__global__ void draw(int width,int height,const int2* spans,const unsigned* indices,
                     Road road,float focal,const unsigned* ids,unsigned* owners,unsigned baseCount,unsigned movingEnd,
                     const Footprint* screen,uchar3* pixels,float* depth,bool backdrop,unsigned char* transmittance,
                     float* actorDepth,MixedPixel* mixed) {
    constexpr int batch=tile*tile;
    __shared__ Footprint cache[batch];
    __shared__ unsigned instance[batch];
    const int x=blockIdx.x*tile+threadIdx.x,y=blockIdx.y*tile+threadIdx.y;
    const int lane=threadIdx.y*tile+threadIdx.x;
    const auto span=spans[blockIdx.y*gridDim.x+blockIdx.x];
    float t=1,r=0,g=0,b=0,z=0,moving=0,movingZ=0;
    float3 front{};
    unsigned owner=0;
    bool done=x>=width || y>=height;
    for(int base=span.x;base<span.y;base+=batch) {
        if(__syncthreads_count(done)==batch) break;
        if(base+lane<span.y) {
            const auto idx=indices[base+lane];
            cache[lane]=screen[idx];
            if(road.texels || owners) instance[lane]=idx<baseCount ? ids[idx] : (idx<movingEnd ? ~0u : 0u);
        }
        __syncthreads();
        if(done) continue;
        for(int k=0;k<min(batch,span.y-base);++k) {
            const auto& q=cache[k];
            const float dx=x+.5f-q.u,dy=y+.5f-q.v;
            const float power=.5f*(q.xx*dx*dx+q.yy*dy*dy)+q.xy*dx*dy;
            if(power<0 || power>5.55f) continue;
            const float alpha=fminf(.999f,q.opacity*__expf(-power));
            if(alpha<1.f/255) continue;
            const float w=t*alpha;
            if(t-w<1.e-4f) { done=true; break; }
            r+=w*q.rgb.x; g+=w*q.rgb.y; b+=w*q.rgb.z; z+=w*q.z;
            if ((road.texels || owners) && instance[k]) {
                moving+=w;
                if(actorDepth || mixed) movingZ+=w*q.z;
                if(mixed) front=plus(front,q.rgb,w);
                if (w>.01f) owner=owner && owner!=instance[k] ? ~0u : instance[k];
            }
            t-=w;
        }
    }
    if(x>=width || y>=height) return;
    const int i=y*width+x;
    const uchar3 bg=backdrop ? pixels[i] : make_uchar3(0,0,0);
    pixels[i]={channel(b,t,bg.x),channel(g,t,bg.y),channel(r,t,bg.z)};
    if(actorDepth && moving>.78f) actorDepth[i]=movingZ/moving;
    if(owners) owners[i]=moving<.02f ? 0 : (moving>.78f && owner ? owner : ~0u);
    if(mixed && owners[i]==~0u) {
        const float w=1-t-moving;
        const uchar4 layer={channel(front.z,0,0),channel(front.y,0,0),channel(front.x,0,0),
                            static_cast<unsigned char>(255*sat(moving)+.5f)};
        mixed[i]={layer,w>.70f*(1-moving) && w>.04f ? (z-movingZ)/w : 1.e30f};
    }
    if(road.texels && t<.15f && moving<.02f)
        pixels[i]=roadColor(road,(x+.5f-width*.5f)/focal,(height*.5f-y-.5f)/focal,z/(1-t),pixels[i]);
    if(transmittance) transmittance[i]=static_cast<unsigned char>(255*t+.5f);
    if(t<.3f) depth[i]=z/(1-t);
    else if(!backdrop) depth[i]=1.e30f;
}

void check(cudaError_t result) {
    if(result!=cudaSuccess) throw std::runtime_error(std::string("Native scene CUDA: ")+cudaGetErrorString(result));
}

template<class T> struct Buffer {
    T* ptr=nullptr;
    size_t capacity=0;
    Buffer()=default;
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    ~Buffer() { if(ptr) cudaFree(ptr); }
    void reserve(size_t n) {
        if(n<=capacity) return;
        if(ptr) check(cudaFree(ptr));
        ptr=nullptr; capacity=0;
        check(cudaMalloc(&ptr,n*sizeof(T)));
        capacity=n;
    }
    void read(std::ifstream& file,size_t n) {
        if(!n) return;
        // Some surface atlases contain hundreds of megabytes of texels.
        // Bound staging memory independently of the scene size.
        std::vector<T> data(std::min(n,(16u<<20)/sizeof(T)));
        reserve(n);
        for(size_t i=0;i<n;i+=data.size()) {
            const auto bytes=std::min(n-i,data.size())*sizeof(T);
            file.read(reinterpret_cast<char*>(data.data()),bytes);
            check(cudaMemcpy(ptr+i,data.data(),bytes,cudaMemcpyHostToDevice));
        }
    }
};

#include "native_pages.cuh"
#include "native_history.cuh"
#include "native_vehicles.cuh"
#include "native_surfaces.cuh"

class Renderer final : public NativeScene {
    std::vector<uint64_t> times;
    // V3 stores the map-to-recording height correction in the static slot.
    // Actors, online observations, perception and overlay depth stay in the
    // original frame. Page selection and static reprojection use the map frame.
    std::vector<float> staticZ;
    unsigned count,tracks,coeffs;
    StaticPages pages;
    TextureHistory history;
    VehicleAtlas vehicles;
    SurfaceAtlas surfaces;
    Buffer<uchar3> distant;
    Buffer<MixedPixel> mixed;
    Buffer<float> actorDepth;
    Buffer<unsigned> ids,indices[2];
    Buffer<Geometry> geometry;
    Buffer<Pose> poses,livePose;
    std::vector<Pose> recorded;
    std::vector<bool> hasAsset;
    Buffer<Splat> observed;
    std::vector<Pose> adjusted;
    uint64_t observedUpload=0;
    Buffer<float3> sh;
    Buffer<Footprint> screen;
    Buffer<Bounds> bins;
    Buffer<uint64_t> ends,keys[2];
    Buffer<int2> spans;
    Buffer<uchar3> pixels,detail,restored,stable[2];
    Buffer<float> staticDepth[2];
    int previous=-1,previousQuality=0,previousSource=0;
    uint64_t previousFrame=0;
    MeshView previousView{};
    Buffer<unsigned> owners;
    Buffer<GridVertex> grids;
    Buffer<uchar3> images;
    uint64_t uploaded=0;
    int uploadedWidth=0,uploadedHeight=0,uploadedCount=0;
    Buffer<unsigned> motionIndex;
    Buffer<char3> displacements;
    unsigned motionCount=0;
    std::vector<unsigned char> types;

    void loadMotion(const std::string& path,const std::vector<unsigned>& labels,bool paged) {
        std::ifstream file(path,std::ios::binary|std::ios::ate);
        file.exceptions(std::ios::badbit|std::ios::failbit);
        const auto size=uint64_t(file.tellg());
        file.seekg(0);
        char magic[8];
        unsigned dims[3];
        file.read(magic,8);
        file.read(reinterpret_cast<char*>(dims),sizeof(dims));
        motionCount=dims[2];
        const auto cells=times.size()*motionCount;
        if(types.empty() || std::memcmp(magic,"RVART001",8) || dims[0]!=times.size() ||
           dims[1]!=count || !motionCount || motionCount>count || cells>100000000 ||
           size!=20+8*times.size()+4*motionCount+sizeof(char3)*cells)
            throw std::runtime_error("Invalid articulation dimensions");
        std::vector<uint64_t> clock(times.size());
        file.read(reinterpret_cast<char*>(clock.data()),clock.size()*8);
        if(clock!=times) throw std::runtime_error("Articulation capture mismatch");
        std::vector<unsigned> rows(motionCount),index(count,~0u);
        file.read(reinterpret_cast<char*>(rows.data()),rows.size()*4);
        for(unsigned i=0;i<motionCount;++i) {
            const auto row=rows[i];
            if(row>=count || (i && row<=rows[i-1]) ||
               (types[labels[row]]!=2 && types[labels[row]]!=3))
                throw std::runtime_error("Invalid articulation layer or row");
            index[row]=i;
        }
        const auto first=paged ? std::count(labels.begin(),labels.end(),0u) : 0;
        motionIndex.reserve(count-first);
        check(cudaMemcpy(motionIndex.ptr,index.data()+first,(count-first)*4,cudaMemcpyHostToDevice));
        displacements.read(file,cells);
    }

    Buffer<uchar4> roadTexels,environment;
    std::vector<float> gains;
    bool timedGains=false;
    unsigned envWidth=0,envHeight=0,envStep=0;

    void loadEnvironment(const std::string& path) {
        std::ifstream file(path,std::ios::binary|std::ios::ate);
        file.exceptions(std::ios::badbit|std::ios::failbit);
        const auto size=uint64_t(file.tellg());
        file.seekg(0);
        char magic[8];
        unsigned dims[4];
        file.read(magic,8);
        file.read(reinterpret_cast<char*>(dims),sizeof(dims));
        envWidth=dims[1]; envHeight=dims[2]; envStep=dims[3];
        timedGains=std::memcmp(magic,"RVENV002",8)==0;
        if((!timedGains && std::memcmp(magic,"RVENV001",8)) || dims[0]!=times.size() || !envStep ||
           !envWidth || !envHeight || envWidth>4096 || envHeight>2048)
            throw std::runtime_error("Invalid RVGS environment dimensions");
        const size_t cells=((times.size()-1)/envStep+2)*envWidth*envHeight;
        const size_t values=18*(timedGains ? times.size() : 1);
        if(cells>64000000 || size!=24+8*times.size()+values*sizeof(float)+cells*4)
            throw std::runtime_error("Invalid RVGS environment size");
        std::vector<uint64_t> clock(times.size());
        file.read(reinterpret_cast<char*>(clock.data()),clock.size()*8);
        if(clock!=times) throw std::runtime_error("Environment capture mismatch");
        gains.resize(values);
        file.read(reinterpret_cast<char*>(gains.data()),values*sizeof(float));
        for(float v:gains)
            if(!(v>=.5f && v<=2)) throw std::runtime_error("Invalid exposure gain");
        environment.read(file,cells);
    }
    Buffer<unsigned char> residual;
    Buffer<float> depth;
    Buffer<unsigned char> scratch;
    cudaStream_t stream=nullptr;
    std::mutex lock;
public:
    bool hasTimedExposure() const override { return timedGains; }

    Renderer(const std::string& path,const NativeOptions& options) {
        history.enabled=options.texture_history;
        std::ifstream file(path,std::ios::binary|std::ios::ate);
        file.exceptions(std::ios::badbit|std::ios::failbit);
        const uint64_t size=file.tellg();
        file.seekg(0);
        char magic[8];
        unsigned dims[4];
        file.read(magic,8);
        file.read(reinterpret_cast<char*>(dims),sizeof(dims));
        count=dims[0]; tracks=dims[2]; coeffs=dims[3];
        const uint64_t frames=dims[1];
        const bool aligned=std::memcmp(magic,"RVGS0003",8)==0;
        const bool layered=aligned || std::memcmp(magic,"RVGS0002",8)==0;
        const uint64_t poseSize=layered ? sizeof(Pose) : 5*sizeof(float);
        if((!layered && std::memcmp(magic,"RVGS0001",8)) || !count || count>10000000 || !frames || frames>1000000 ||
           !tracks || frames*tracks>20000000 || (coeffs!=4 && coeffs!=9 && coeffs!=16) ||
           size!=24+(layered ? tracks : 0)+frames*(8+tracks*poseSize)+count*(4+sizeof(Geometry)+coeffs*sizeof(float3)))
            throw std::runtime_error("Invalid RVGS header or file size");
        times.resize(frames);
        file.read(reinterpret_cast<char*>(times.data()),frames*8);
        std::vector<unsigned> labels(count);
        file.read(reinterpret_cast<char*>(labels.data()),count*4);
        if(*std::max_element(labels.begin(),labels.end())>=tracks ||
           std::adjacent_find(times.begin(),times.end(),std::greater_equal<uint64_t>())!=times.end())
            throw std::runtime_error("Invalid RVGS instance or time index");

        if(layered) {
            types.resize(tracks);
            file.read(reinterpret_cast<char*>(types.data()),tracks);
            if(types[0]!=0 || std::any_of(types.begin()+1,types.end(),[](auto t){return !t || t>4;}))
                throw std::runtime_error("Invalid RVGS layer table");
        }
        // Convert yaw-only scenes once. Bound host memory even for long recordings.
        const size_t total=frames*tracks;
        if(aligned) staticZ.reserve(frames);
        if(options.live) {
            if(!layered) throw std::runtime_error("Live actors require a layered RVGS scene");
            recorded.reserve(total);
            hasAsset.resize(tracks);
            for(auto label:labels) hasAsset[label]=true;
            livePose.reserve(2*tracks);
            adjusted.resize(2*tracks);
        }
        poses.reserve(total);
        std::vector<Pose> batch(std::min<size_t>(total,65536));
        std::vector<float> legacy(layered ? 0 : batch.size()*5);
        for(size_t start=0;start<total;start+=batch.size()) {
            const auto n=std::min(batch.size(),total-start);
            if(layered) file.read(reinterpret_cast<char*>(batch.data()),n*sizeof(Pose));
            else file.read(reinterpret_cast<char*>(legacy.data()),n*poseSize);
            for(size_t i=0;i<n;++i) {
                auto& p=batch[i];
                if(!layered) {
                    const auto* v=legacy.data()+5*i;
                    const float angle=.5f*std::atan2(v[4],v[3]);
                    p={v[0],v[1],v[2],v[3] || v[4] ? std::cos(angle) : 0.f,0,0,std::sin(angle)};
                }
                const float norm=p.w*p.w+p.i*p.i+p.j*p.j+p.k*p.k;
                if(!std::isfinite(norm) || !std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) ||
                   (norm!=0 && std::abs(norm-1)>.00021f) ||
                   (layered && (start+i)%tracks==0 && (p.x || p.y || ((!aligned || start+i==0) && p.z)
                                                        || p.w!=1 || p.i || p.j || p.k)))
                    throw std::runtime_error("Invalid RVGS rigid transform");
                if(aligned && (start+i)%tracks==0) staticZ.push_back(p.z);
            }
            if(options.live) recorded.insert(recorded.end(),batch.begin(),batch.begin()+n);
            check(cudaMemcpy(poses.ptr+start,batch.data(),n*sizeof(Pose),cudaMemcpyHostToDevice));
        }
        if(!options.vehicle_textures.empty())
            vehicles.load(options.vehicle_textures,times,types,count,poses.ptr);
        if(!options.static_textures.empty())
            surfaces.load(options.static_textures,times,staticZ,count);
        if(!options.motion.empty()) loadMotion(options.motion,labels,options.static_budget!=0);
        if(!options.environment.empty()) loadEnvironment(options.environment);
        if(options.static_budget) count=pages.init(file,labels,coeffs,options.static_budget,ids,geometry,sh);
        else {
            ids.reserve(count);
            check(cudaMemcpy(ids.ptr,labels.data(),count*4,cudaMemcpyHostToDevice));
            geometry.read(file,count);
            sh.read(file,count*coeffs);
        }
        screen.reserve(count); bins.reserve(count); ends.reserve(count);
        // Trigger lazy CUDA module loading before the playback clock starts.
        cudaFuncAttributes attr{};
        check(cudaFuncGetAttributes(&attr,project));
        check(cudaFuncGetAttributes(&attr,texturePass));
        if(vehicles.spans.ptr) check(cudaFuncGetAttributes(&attr,vehiclePass));
        if(surfaces.enabled()) check(cudaFuncGetAttributes(&attr,surfacePass));
        check(cudaFuncGetAttributes(&attr,detailPass));
        check(cudaFuncGetAttributes(&attr,stabilize));
        check(cudaFuncGetAttributes(&attr,recoverDetail));
        check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    }
    ~Renderer() override { cudaStreamDestroy(stream); }

    std::vector<ActorShift> match(uint64_t frame,uint64_t stamp,
                                  const std::vector<LiveTrack>& observations) const override {
        if(recorded.empty() || frame>=times.size() || times[frame]!=stamp)
            throw std::runtime_error("Live actor clock mismatch");
        const auto* table=recorded.data()+frame*tracks;
        struct Edge {float cost; unsigned slot; const LiveTrack* object;};
        std::vector<Edge> edges;
        for(unsigned i=1;i<tracks;++i) {
            const auto& p=table[i];
            if(!hasAsset[i] || !(p.w || p.i || p.j || p.k)) continue;
            for(const auto& o:observations) {
                if(o.id<0 || o.category<0 || o.category>2 || types[i]!=o.category+1 ||
                   !(std::abs(p.z-o.z)<1.3f)) continue;
                const float d=std::hypot(p.x-o.x,p.y-o.y);
                if(d<(o.category==0 ? 2.2f : .95f)) edges.push_back({d,i,&o});
            }
        }
        std::sort(edges.begin(),edges.end(),[](const Edge& a,const Edge& b){return a.cost<b.cost;});
        std::vector<int> used;
        std::vector<ActorShift> out(tracks);
        for(const auto& e:edges) {
            const auto& o=*e.object;
            if(out[e.slot].track>=0 || std::find(used.begin(),used.end(),o.id)!=used.end()) continue;
            used.push_back(o.id);
            const auto& p=table[e.slot];
            out[e.slot]={o.x-p.x,o.y-p.y,std::clamp(o.z-p.z,-.25f,.25f),o.id};
        }
        return out;
    }

    void render(const MeshView& m,uint64_t frame,uint64_t stamp,unsigned char* bgr,
                float* z,bool backdrop,unsigned char* transmittance,
                const NativeRefinement* refinement) override {
        if(frame>=times.size() || times[frame]!=stamp)
            throw std::runtime_error("Native scene frame/timestamp mismatch");
        if(m.width<1 || m.height<1 || m.width>4096 || m.height>4096 || !(m.focal>0) || !bgr || !z)
            throw std::runtime_error("Invalid native scene target");
        std::lock_guard<std::mutex> guard(lock);
        const dim3 grid((m.width+tile-1)/tile,(m.height+tile-1)/tile);
        const size_t n=m.width*m.height,tiles=grid.x*grid.y;
        pixels.reserve(n); depth.reserve(n); spans.reserve(tiles);
        const int quality=refinement ? refinement->quality : 73;
        const bool texture=refinement && quality>=74 && refinement->cameras>0;
        if (quality<73 || quality>79) throw std::runtime_error("Unsupported refinement stage");
        const bool applySurfaces=surfaces.enabled() && quality==79 && !backdrop;
        if(transmittance || texture || applySurfaces) residual.reserve(n);
        if(applySurfaces && texture) distant.reserve(n);
        Views views{};
        if(texture) {
            const auto& ref=*refinement;
            const int w=ref.grid_width,h=ref.grid_height;
            if(ref.cameras>6 || w<2 || h<2 || w>1024 || h>1024 || !(ref.ground_height>0))
                throw std::runtime_error("Invalid camera projection batch");
            if(environment.ptr) {
                views.env=environment.ptr+(frame/envStep)*envWidth*envHeight;
                views.envWidth=envWidth; views.envHeight=envHeight;
                views.mix=float(frame%envStep)/envStep;
            }
            views.width=w; views.height=h; views.quality=quality;
            views.ground=ref.ground_height; views.count=ref.cameras;
            const size_t cells=size_t(w)*h;
            const bool resized=w!=uploadedWidth || h!=uploadedHeight || ref.cameras!=uploadedCount;
            const bool upload=!ref.upload_id || uploaded!=ref.upload_id || resized ||
                (history.enabled && history.invalidated(ref,frame,stamp));
            const size_t batch=ref.cameras*cells;
            const int slots=history.capacity(batch);
            if(upload) {
                uploaded=0;
                if(history.enabled) history.advance(ref,slots,resized,frame,stamp);
            }
            grids.reserve(slots*batch);
            images.reserve(slots*batch*16);
            for(int k=0;k<ref.cameras;++k) {
                auto& c=views.cameras[k];
                c=ref.views[k];
                if(environment.ptr) {
                    // Timed RGB gains already include relative brightness calibration.
                    if(timedGains) c.gain=1.f;
                    const size_t offset=(timedGains ? frame*18 : 0)+3*k;
                    for(int j=0;j<3;++j) c.color_gain[j]=gains[offset+2-j];
                }
                if(!c.bgr || !c.grid) throw std::runtime_error("Missing RGB-D camera");
                auto* grid=grids.ptr+history.active*batch+k*cells;
                auto* image=images.ptr+(history.active*batch+k*cells)*16;
                if(upload) {
                    check(cudaMemcpyAsync(grid,c.grid,cells*sizeof(GridVertex),cudaMemcpyHostToDevice,stream));
                    check(cudaMemcpyAsync(image,c.bgr,cells*16*sizeof(uchar3),cudaMemcpyHostToDevice,stream));
                }
                c.grid=grid;
                c.bgr=reinterpret_cast<const unsigned char*>(image);
            }
            uploadedWidth=w; uploadedHeight=h; uploadedCount=ref.cameras;
            uploaded=ref.upload_id;
            if(slots>1) history.select(m,views,frame,stamp,staticZ);
        }
        const Pose* adjacent=nullptr;
        float fraction=0;
        Road road{};
        if (refinement) {
            const auto& ref=*refinement;
            const auto delta=ref.motion_ns;
            if ((delta>0 && frame+1<times.size()) || (delta<0 && frame>0)) {
                const auto next=delta>0 ? frame+1 : frame-1;
                const auto span=delta>0 ? times[next]-stamp : stamp-times[next];
                if (span<=250000000) {
                    fraction=std::min(1.,std::abs(double(delta))/span);
                    adjacent=poses.ptr+next*tracks;
                }
            }
            if (ref.road) {
                if(ref.width<2 || ref.height<2 || ref.width>4096 || ref.height>4096)
                    throw std::runtime_error("Invalid native road texture");
                const size_t area=size_t(ref.width)*ref.height;
                roadTexels.reserve(area);
                check(cudaMemcpyAsync(roadTexels.ptr,ref.road,area*sizeof(uchar4),cudaMemcpyHostToDevice,stream));
                road.texels=roadTexels.ptr;
                road.width=ref.width; road.height=ref.height;
                std::copy_n(ref.inverse,9,road.inverse);
            }
        }
        Articulation motion{};
        if(motionCount) {
            const auto next=adjacent ? size_t(adjacent-poses.ptr)/tracks : frame;
            motion={motionIndex.ptr,displacements.ptr+frame*motionCount,displacements.ptr+next*motionCount};
        }
        const Pose* currentPose=poses.ptr+frame*tracks;
        const auto* live=refinement ? refinement->live : nullptr;
        if(live && (recorded.empty() || live->shifts.size()!=tracks || live->samples.size()>24000))
            throw std::runtime_error("Invalid live actor snapshot");
        if(!recorded.empty() && !live) throw std::runtime_error("Missing live actor snapshot");
        if(live) {
            const auto next=adjacent ? size_t(adjacent-poses.ptr)/tracks : frame;
            for(int b=0;b<2;++b) for(unsigned j=0;j<tracks;++j) {
                Pose p=recorded[(b ? next : frame)*tracks+j];
                const auto& delta=live->shifts[j];
                if(j && delta.track<0) p={};
                else if(j) {p.x+=delta.x; p.y+=delta.y; p.z+=delta.z;}
                adjusted[b*tracks+j]=p;
            }
            check(cudaMemcpyAsync(livePose.ptr,adjusted.data(),adjusted.size()*sizeof(Pose),cudaMemcpyHostToDevice,stream));
            currentPose=livePose.ptr;
            if(adjacent) adjacent=livePose.ptr+tracks;
        }
        MeshView sceneView=m;
        sceneView.far_plane=std::min(m.far_plane,staticZ.empty() ? 65.f : 120.f);
        MeshView mapView=sceneView;
        float staticDelta=0;
        if(!staticZ.empty()) {
            const auto next=adjacent ? (refinement->motion_ns>0 ? frame+1 : frame-1) : frame;
            staticDelta=fraction*(staticZ[next]-staticZ[frame]);
            views.staticDelta=staticDelta;
            mapView.eye[2]-=staticZ[frame]+staticDelta;
        }
        const unsigned baseCount=pages.enabled() ? pages.select(mapView,geometry.ptr,sh.ptr,stream) : count;
        const unsigned movers=live ? live->samples.size() : 0;
        const auto* measured=refinement ? refinement->measured : nullptr;
        if(measured && measured->size()>500000) throw std::runtime_error("Invalid rolling surface size");
        const unsigned extra=movers+(measured ? measured->size() : 0);
        const unsigned active=baseCount+extra;
        const float clearance=refinement ? refinement->static_clearance : 0;
        if(extra) {
            const auto capacity=24000u+(measured ? std::max<size_t>(65536,measured->size()) : 0);
            observed.reserve(capacity);
            screen.reserve(count+capacity); bins.reserve(count+capacity); ends.reserve(count+capacity);
            if(!refinement->upload_id || refinement->upload_id!=observedUpload) {
                if(movers) check(cudaMemcpyAsync(observed.ptr,live->samples.data(),movers*sizeof(Splat),
                                                cudaMemcpyHostToDevice,stream));
                if(extra>movers) check(cudaMemcpyAsync(observed.ptr+movers,measured->data(),
                                      (extra-movers)*sizeof(Splat),cudaMemcpyHostToDevice,stream));
                observedUpload=refinement->upload_id;
            }
            projectObserved<<<(extra+255)/256,256,0,stream>>>(m,extra,movers,observed.ptr,
                screen.ptr+baseCount,bins.ptr+baseCount,ends.ptr+baseCount,clearance);
        }
        const int blocks=(active+255)/256;
        project<<<blocks,256,0,stream>>>(sceneView,baseCount,geometry.ptr,ids.ptr,currentPose,
            adjacent,fraction,sh.ptr,coeffs,screen.ptr,bins.ptr,ends.ptr,quality>=77,motion,pages.enabled(),staticDelta,clearance);
        size_t bytes=0;
        check(cub::DeviceScan::InclusiveSum(nullptr,bytes,ends.ptr,ends.ptr,int(active),stream));
        scratch.reserve(bytes);
        check(cub::DeviceScan::InclusiveSum(scratch.ptr,bytes,ends.ptr,ends.ptr,int(active),stream));
        uint64_t entries=0;
        check(cudaMemcpyAsync(&entries,ends.ptr+active-1,sizeof(entries),cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));
        if(entries>32000000) throw std::runtime_error("Native scene tile workspace exceeded");
        check(cudaMemsetAsync(spans.ptr,0,tiles*sizeof(int2),stream));
        if(entries) {
            for(auto& buffer:keys) buffer.reserve(entries+entries/8);
            for(auto& buffer:indices) buffer.reserve(entries+entries/8);
            emit<<<blocks,256,0,stream>>>(active,grid.x,screen.ptr,bins.ptr,ends.ptr,keys[0].ptr,indices[0].ptr);
            auto sort=[&](void* temp) {
                check(cub::DeviceRadixSort::SortPairs(temp,bytes,keys[0].ptr,keys[1].ptr,
                    indices[0].ptr,indices[1].ptr,int(entries),0,48,stream));
            };
            sort(nullptr);
            scratch.reserve(bytes);
            sort(scratch.ptr);
            ranges<<<(entries+255)/256,256,0,stream>>>(entries,keys[1].ptr,spans.ptr);
        }
        if(backdrop) {
            check(cudaMemcpyAsync(pixels.ptr,bgr,3*n,cudaMemcpyHostToDevice,stream));
            check(cudaMemcpyAsync(depth.ptr,z,4*n,cudaMemcpyHostToDevice,stream));
        }
        const bool applyVehicles=vehicles.spans.ptr && quality==79;
        const bool label=texture || applyVehicles || applySurfaces;
        if(label) owners.reserve(n);
        if(applyVehicles) actorDepth.reserve(n);
        if(applySurfaces) mixed.reserve(n);
        draw<<<grid,dim3(tile,tile),0,stream>>>(m.width,m.height,spans.ptr,indices[1].ptr,
                                               road,m.focal,ids.ptr,label ? owners.ptr : nullptr,
                                               baseCount,baseCount+movers,screen.ptr,
                                               pixels.ptr,depth.ptr,backdrop,(transmittance || texture || applySurfaces) ? residual.ptr : nullptr,
                                               applyVehicles ? actorDepth.ptr : nullptr,applySurfaces ? mixed.ptr : nullptr);
        if(texture) texturePass<<<(n+255)/256,256,0,stream>>>(m,views,depth.ptr,residual.ptr,
            owners.ptr,currentPose,adjacent,fraction,pixels.ptr,applySurfaces ? distant.ptr : nullptr);
        if(applySurfaces) surfacePass<<<(n+255)/256,256,0,stream>>>(mapView,surfaces.select(mapView),
            depth.ptr,owners.ptr,residual.ptr,mixed.ptr,texture ? distant.ptr : nullptr,pixels.ptr);
        const uchar3* color=pixels.ptr;
        int current=-1;
        History old{};
        if(texture && quality>=78 && refinement->temporal && !backdrop) {
            current=previous==0 ? 1 : 0;
            stable[current].reserve(n);
            staticDepth[current].reserve(n);
            const auto& p=previousView;
            float distance2=0,forward=0,right=0;
            for(int k=0;k<3;++k) {
                const float delta=p.eye[k]-mapView.eye[k];
                distance2+=delta*delta;
                forward+=m.axes[6+k]*p.axes[6+k];
                right+=m.axes[k]*p.axes[k];
            }
            if(previous>=0 && !refinement->reset && previousQuality==quality &&
               previousSource==refinement->pose_source && previousFrame<=frame && frame-previousFrame<=1 &&
               stamp-times[previousFrame]<=250000000 && p.width==m.width && p.height==m.height &&
               distance2<9 && forward>.95f && right>.95f && fabsf(p.focal-m.focal)<.15f*m.focal) {
                old={p,stable[previous].ptr,staticDepth[previous].ptr,frame==previousFrame ? .28f : (timedGains ? .78f : .70f)};
            }
        }
        PanelHistory panel{};
        if(applyVehicles) {
            if(vehicles.panelCount) {
                auto& bodies=vehicles.bodies[current==1 ? 1 : 0];
                bodies.reserve(vehicles.panelCount);
                panel.now=bodies.ptr;
                if(live) {
                    vehicles.shifts.reserve(tracks);
                    check(cudaMemcpyAsync(vehicles.shifts.ptr,live->shifts.data(),tracks*sizeof(ActorShift),
                                          cudaMemcpyHostToDevice,stream));
                }
                preparePanels<<<(tracks+127)/128,128,0,stream>>>(m,tracks,currentPose,adjacent,fraction,
                    vehicles.spans.ptr,vehicles.photos.ptr,vehicles.panels.ptr,
                    live ? vehicles.shifts.ptr : nullptr,panel.now);
                if(current>=0) {
                    vehicles.hits[current].reserve(n);
                    panel.hits=vehicles.hits[current].ptr;
                    if(old.colors) {
                        panel.old=old;
                        panel.filtered=stable[current].ptr;
                        panel.last=vehicles.bodies[previous].ptr;
                        panel.previous=vehicles.hits[previous].ptr;
                    }
                }
            }
            vehiclePass<<<(n+255)/256,256,0,stream>>>(m,owners.ptr,actorDepth.ptr,currentPose,adjacent,fraction,
                vehicles.spans.ptr,vehicles.photos.ptr,vehicles.pixels.ptr,pixels.ptr,
                vehicles.panels.ptr,vehicles.planes.ptr,panel);
        }
        if(current>=0) {
            stabilize<<<(n+255)/256,256,0,stream>>>(mapView,old,pixels.ptr,depth.ptr,owners.ptr,
                stable[current].ptr,staticDepth[current].ptr,panel.last ? panel.hits : nullptr,
                timedGains ? residual.ptr : nullptr);
            restored.reserve(n);
            if(old.colors) {
                recoverDetail<<<(n+255)/256,256,0,stream>>>(m.width,m.height,stable[current].ptr,
                    staticDepth[current].ptr,pixels.ptr,restored.ptr,panel.hits,timedGains);
                color=restored.ptr;
            }
        }
        if(quality>=77) {
            detail.reserve(n);
            detailPass<<<(n+255)/256,256,0,stream>>>(m.width,m.height,color,depth.ptr,detail.ptr);
            color=detail.ptr;
        }
        check(cudaGetLastError());
        if(transmittance) check(cudaMemcpyAsync(transmittance,residual.ptr,n,cudaMemcpyDeviceToHost,stream));
        check(cudaMemcpyAsync(bgr,color,3*n,cudaMemcpyDeviceToHost,stream));
        check(cudaMemcpyAsync(z,depth.ptr,4*n,cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));
        previous=current;
        previousFrame=frame;
        previousView=mapView;
        previousQuality=quality;
        previousSource=refinement ? refinement->pose_source : 0;
    }
};
} // namespace

std::shared_ptr<NativeScene> loadNativeScene(const std::string& path,const NativeOptions& options) {
    return std::make_shared<Renderer>(path,options);
}
} // namespace lidar_core::nodes::view
