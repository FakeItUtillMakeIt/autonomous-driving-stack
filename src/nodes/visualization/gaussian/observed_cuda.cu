#include "observed_cuda.h"
#include <cuda_runtime.h>
#include <atomic>
#include <cstring>
#include <mutex>

namespace lidar_core::nodes::view {
namespace {

constexpr int W=16,H=8,span=W+6,area=span*(H+4),threads=W*H;
struct Ray { float z; uchar4 color; };
struct Tile {
    Ray ray[area];
    // One insertion-sorted list per thread. The second dimension keeps
    // neighbours in different banks even when the list lengths differ.
    unsigned order[35][threads];
};
__device__ float importance(uchar4 c,uchar4 d,int x,int y) {
    const int delta=abs(int(c.x)-d.x)+abs(int(c.y)-d.y)+abs(int(c.z)-d.z);
    const int r=x*x+y*y;
    if (delta>175 && r>1) return 0;
    return (d.w?1.85f:1.f)/((.55f+r)*(1+.00022f*delta*delta));
}

__device__ float fit(const uchar4 color,const int lane,const int center,Tile& tile,float& d) {
    int n=0;
    float weight=0;
    for (int y=-2;y<=2;++y) {
        for (int x=-3;x<=3;++x) {
            const int j=center+x+span*y;
            const Ray a=tile.ray[j];
            if (!(a.z>1.5f)) continue;
            const float w=importance(color,a.color,x,y);
            if (!w) continue;
            weight+=w;
            int k=n++;
            while (k && tile.ray[tile.order[k-1][lane]].z>a.z) {
                tile.order[k][lane]=tile.order[k-1][lane];
                --k;
            }
            tile.order[k][lane]=j;
        }
    }
    if (n<2) return 0;
    float half=.5f*weight,median=0;
    for (int i=0;i<n;++i) {
        const int j=tile.order[i][lane];
        const Ray a=tile.ray[j];
        median=a.z;
        half-=importance(color,a.color,j%span-center%span,j/span-center/span);
        if (half<=0) break;
    }
    const float band=.14f+.062f*median;
    float mass=0,sum=0,X=0,Y=0,XX=0,XY=0,YY=0,XD=0,YD=0;
    int count=0;
    bool fresh=false;
    for (int i=0;i<n;++i) {
        const int j=tile.order[i][lane];
        const Ray a=tile.ray[j];
        if (fabsf(a.z-median)>band) continue;
        ++count;
        fresh|=a.color.w!=0;
        const int x=j%span-center%span,y=j/span-center/span;
        const float m=importance(color,a.color,x,y);
        const float u=m*x,v=m*y,w=m/a.z;
        mass+=m; sum+=w; X+=u; Y+=v;
        XX+=u*x; XY+=v*x; YY+=v*y;
        XD+=w*x; YD+=w*y;
    }
    if (count<2 || mass<.12f || mass<.53f*weight) return 0;
    const float delta=fabsf(median*d-1);
    if (delta>.20f && (count<3 || mass<.36f || (!fresh && count<5))) return 0;
    if (delta>.45f && (mass<.72f || count<4 || (!fresh && count<6))) return 0;
    float estimate=sum/mass;
    if (count>=4) {
        XX+=.08f-X*X/mass; XY-=X*Y/mass; YY+=.08f-Y*Y/mass;
        XD-=X*estimate; YD-=Y*estimate;
        const float det=XX*YY-XY*XY;
        if (det>.01f) {
            const float offset=(X*(YY*XD-XY*YD)+Y*(XX*YD-XY*XD))/(mass*det);
            estimate-=fmaxf(-.04f*estimate,fminf(.04f*estimate,offset));
        }
    }
    const float gain=fminf(.985f,mass/(mass+(fresh?.055f:.16f)));
    d=d>0 ? d+gain*(estimate-d) : estimate;
    return fminf(6.f,mass);
}

__global__ void observe(int w,int h,float* inv,float* trust,const float* z,
                        const uchar3* rgb,const unsigned char* live,
                        const unsigned char* blocked,ObservedCounts* counts) {
    __shared__ Tile tile;
    const int lane=threadIdx.x;
    const int bx=blockIdx.x*W,by=blockIdx.y*H;
    for (int j=lane;j<area;j+=threads) {
        const int x=bx+j%span-3,y=by+j/span-2;
        Ray a{};
        if (x>=0 && x<w && y>=0 && y<h) {
            const int i=y*w+x;
            const auto c=rgb[i];
            a={blocked[i]?0.f:z[i],make_uchar4(c.x,c.y,c.z,live[i])};
        }
        tile.ray[j]=a;
    }
    __syncthreads();
    const int x=bx+lane%W,y=by+lane/W;
    if (x>=w || y>=h) return;
    const int i=y*w+x,center=(lane/W+2)*span+lane%W+3;
    float d=inv[i],t=0;
    const bool missing=!(d>0);
    if (live[i]) {
        d=1/z[i]; t=8;
        atomicAdd(&counts->live,1u);
    } else if (!blocked[i]) {
        t=fit(tile.ray[center].color,lane,center,tile,d);
        if (t) {
            atomicAdd(&counts->corrected,1u);
            if (z[i]>0) atomicAdd(&counts->temporal,1u);
        }
    }
    if (t && missing) atomicAdd(&counts->filled,1u);
    inv[i]=d;
    trust[i]=t;
}

std::atomic<std::uint64_t> completed{0};
// cameraBatch spawns transient threads; per-thread storage would allocate on
// every input. Lease up to six persistent, independently synchronized slots.
struct Slot {
    std::mutex lock;
    cudaStream_t stream=nullptr;
    unsigned char* device=nullptr;
    unsigned char* host=nullptr;
    size_t capacity=0;
    void clear() {
        if (device) cudaFree(device);
        if (host) cudaFreeHost(host);
        host=device=nullptr;
        capacity=0;
    }
    ~Slot() {
        clear();
        if (stream) cudaStreamDestroy(stream);
    }
    bool reserve(size_t bytes) {
        if (!stream && cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)!=cudaSuccess) return false;
        if (capacity>=bytes) return true;
        clear();
        if (cudaMalloc(&device,bytes)!=cudaSuccess || cudaMallocHost(&host,bytes)!=cudaSuccess) {
            clear();
            cudaGetLastError();
            return false;
        }
        capacity=bytes;
        return true;
    }
};
} // namespace

std::uint64_t observedCudaCount() { return completed.load(std::memory_order_relaxed); }

bool observedCuda(int w,int h,float* inverse,const float* anchors,const unsigned char* live,
                  const unsigned char* rgb,const unsigned char* blocked,float* trust,
                  ObservedCounts& counts) {
    if (w<1 || h<1 || size_t(w)*h>1000000 || !inverse || !anchors || !live || !rgb ||
        !blocked || !trust) return false;
    int device=-1;
    if (cudaGetDevice(&device)!=cudaSuccess || device!=0) return false;
    static Slot slots[6];
    const size_t n=size_t(w)*h,b=n*sizeof(float),out=2*b+sizeof(counts);
    for (auto& slot:slots) {
        std::unique_lock<std::mutex> hold(slot.lock,std::try_to_lock);
        if (!hold) continue;
        if (!slot.reserve(3*b+5*n+sizeof(counts))) return false;
        auto* a=slot.host;
        auto* d=slot.device;
        auto stream=slot.stream;
        // Layout: inv | trust | counts | Z | RGB | live | blocked.
        // Input and output share pinned storage. Stage results before exposing
        // them to callers so any failed transfer can safely use the CPU path.
        std::memcpy(a,inverse,b);
        std::memcpy(a+out,anchors,b);
        std::memcpy(a+out+b,rgb,3*n);
        std::memcpy(a+out+b+3*n,live,n);
        std::memcpy(a+out+b+4*n,blocked,n);
        bool ok=cudaMemcpyAsync(d,a,b,cudaMemcpyHostToDevice,stream)==cudaSuccess &&
                cudaMemcpyAsync(d+out,a+out,b+5*n,cudaMemcpyHostToDevice,stream)==cudaSuccess &&
                cudaMemsetAsync(d+2*b,0,sizeof(counts),stream)==cudaSuccess;
        if (ok) {
            observe<<<dim3((w+W-1)/W,(h+H-1)/H),threads,0,stream>>>(w,h,
                reinterpret_cast<float*>(d),reinterpret_cast<float*>(d+b),
                reinterpret_cast<float*>(d+out),reinterpret_cast<uchar3*>(d+out+b),
                d+out+b+3*n,d+out+b+4*n,reinterpret_cast<ObservedCounts*>(d+2*b));
            ok=cudaGetLastError()==cudaSuccess &&
               cudaMemcpyAsync(a,d,out,cudaMemcpyDeviceToHost,stream)==cudaSuccess;
        }
        if (cudaStreamSynchronize(stream)!=cudaSuccess || !ok) return false;
        std::memcpy(inverse,a,b);
        std::memcpy(trust,a+b,b);
        std::memcpy(&counts,a+2*b,sizeof(counts));
        completed.fetch_add(1,std::memory_order_relaxed);
        return true;
    }
    return false;
}
} // namespace lidar_core::nodes::view
