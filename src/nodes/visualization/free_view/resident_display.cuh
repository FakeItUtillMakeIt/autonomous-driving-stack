// Included inside the raster backend's anonymous namespace. The two
// workspaces retain native-resolution source images, grids and point buffers.
// Only the final BGR + Z and a few counters are downloaded.
constexpr float invalidZ=1.e30f;
__device__ bool validZ(float d) { return d>.1f && d<1.e20f; }
__device__ uchar3 mixRGB(uchar3 a,uchar3 b,float f) {
    return make_uchar3(channel(a.x+f*(b.x-a.x)),channel(a.y+f*(b.y-a.y)),channel(a.z+f*(b.z-a.z)));
}
__device__ float deltaRGB(uchar3 a,uchar3 b) {
    float x=a.x-b.x,y=a.y-b.y,z=a.z-b.z;
    return x*x+y*y+z*z;
}
__device__ int neighbor(int x,int y,int w,int h,int k,int r) {
    const int u=x+((k&1)?1:-1)*(k<2 || k>=4?r:0);
    const int v=y+((k&1)?1:-1)*(k<2?0:(k>=6?-r:r));
    return unsigned(u)<unsigned(w) && unsigned(v)<unsigned(h) ? v*w+u : -1;
}

// Validate the nearest splat independently of historical visibility.
__global__ void cleanDepth(const float* in,float* out,const unsigned char* map,
                           const float* mask,int w,int h) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=w*h) return;
    const float z=in[i];
    out[i]=z;
    if (!map[i] || !validZ(z)) return;
    if (mask && z>mask[i]+.55f) {out[i]=invalidZ; return;}
    int r=max(3,h/108),hits=0,valid=0;
    int votes=0;
    for (int k=0;k<8;++k) {
        int j=neighbor(i%w,i/w,w,h,k,r);
        if (j<0) continue;
        ++valid;
        if (fabsf(in[j]-z)<.25f+.035f*z) {++hits; votes|=1<<k;}
    }
    if (2*hits>valid) return;
    for (int k=0;k<8;k+=2) if (((votes>>k)&3)==3) {
        bool line=true;
        for (int d=1;d<r;++d) for (int side=k;side<=k+1;++side) {
            int j=neighbor(i%w,i/w,w,h,side,d);
            if (j<0 || fabsf(in[j]-z)>.25f+.035f*z) line=false;
        }
        if (line) return;
    }
    out[i]=invalidZ;
}

// A forward Z-buffer retains *observed* surfaces that are newly disoccluded.
// Never propagate an earlier warp or the colour-only reconstruction pyramid.
__global__ void forwardHistory(MeshView old,MeshView view,const float* d,const uchar3* image,Fragment* dest) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const int w=view.width,h=view.height;
    if (i>=w*h) return;
    const float z=d[i];
    if (!(z>1.5f && z<55)) return;
    const float x=(i%w-(w-1)*.5f)/old.focal,y=((h-1)*.5f-i/w)/old.focal;
    float p[3]{};
    for (int k=0;k<3;++k) {
        const float a=old.eye[k]-view.eye[k]+z*(old.axes[6+k]+x*old.axes[k]+y*old.axes[k+3]);
        for (int r=0;r<3;++r) p[r]+=view.axes[3*r+k]*a;
    }
    if (!(p[2]>1.5f && p[2]<55)) return;
    int u=__float2int_rn((w-1)*.5f+view.focal*p[0]/p[2]);
    int v=__float2int_rn((h-1)*.5f-view.focal*p[1]/p[2]);
    if (unsigned(u)>=unsigned(w) || unsigned(v)>=unsigned(h)) return;
    auto b=image[i];
    atomicMin(dest+v*w+u,(Fragment(__float_as_uint(p[2]))<<32)|unsigned(b.x)|(b.y<<8)|(b.z<<16));
}

__global__ void combineSurfaces(int w,int h,const float* original,const uchar3* current,
        const float* past,const uchar3* pastRGB,const float* mask,const Fragment* projected,
        float* clean,uchar3* color,float* saved,int* counts) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=w*h) return;
    float d=original[i];
    auto c=current[i];
    const bool blocked=mask && mask[i]<1.e20f;
    const int x=i%w,y=i/w;
    const bool interior=x>0 && y>0 && x+1<w && y+1<h;
    if (past && !blocked && interior) {
        float z=past[i],eps=.14f+.02f*z;
        if (z>1.5f && z<55) {
            if (!validZ(d)) {
                int agree=0,far=0;
                float nearest=invalidZ;
                for (int k=0;k<4;++k) {
                    const int j=neighbor(x,y,w,h,k,1);
                    nearest=fminf(nearest,original[j]);
                    far+=validZ(original[j]) && original[j]>z+2*eps;
                    agree+=fabsf(past[j]-z)<eps;
                }
                if (agree>=2 && nearest>=z-eps && !(far>=3 && nearest>z+2*eps)) {
                    d=z; c=pastRGB[i];
                }
            } else if (fabsf(z-d)<eps && deltaRGB(c,pastRGB[i])<8400)
                c=mixRGB(c,pastRGB[i],.48f*(1-fabsf(z-d)/eps));
        }
    }
    saved[i]=blocked ? invalidZ : d;
    if (!validZ(d) && !blocked && projected && interior && projected[i]!=~Fragment(0)) {
        const auto a=projected[i];
        const float z=__uint_as_float(unsigned(a>>32));
        const float eps=.12f+.025f*z;
        int agree=0;
        bool conflict=false;
        for (int k=0;k<8;++k) {
            const int j=neighbor(x,y,w,h,k,1);
            const float q=__uint_as_float(unsigned(projected[j]>>32));
            agree+=fabsf(q-z)<eps;
            conflict|=validZ(original[j]) && fabsf(original[j]-z)>2*eps;
        }
        if (agree>=3 && !conflict) {
            d=z; c=make_uchar3(a,a>>8,a>>16);
            atomicAdd(counts+1,1);
        }
    }
    clean[i]=d;
    color[i]=c;
}

// Reconstruct only short spans bracketed on BOTH sides of the same physical
// surface. Read immutable depth, never extend a previous interpolation.
__global__ void bracketSurfaces(int w,int h,const float* src,const uchar3* rgb,const float* limit,
                                float* dest,uchar3* dst,int* counts) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=w*h) return;
    dest[i]=src[i]; dst[i]=rgb[i];
    if (validZ(src[i])) return;
    const int x=i%w,y=i/w;
    if (!limit || limit[i]>1.e20f) {
        int radius=min(24,max(6,h/45)),best=2*radius+1;
        for (int axis=0;axis<8;axis+=2) {
            int a=-1,b=-1,da=0,db=0;
            for (int j=1;j<=radius && j<best;++j) {
                if (a<0) {
                    int k=neighbor(x,y,w,h,axis,j);
                    if (k<0 || (limit && limit[k]<1.e20f)) break;
                    if (validZ(src[k])) {a=k;da=j;}
                }
                if (b<0) {
                    int k=neighbor(x,y,w,h,axis+1,j);
                    if (k<0 || (limit && limit[k]<1.e20f)) break;
                    if (validZ(src[k])) {b=k;db=j;}
                }
                if (a>=0 && b>=0) break;
            }
            if (a<0 || b<0 || da+db>=best) continue;
            const float lo=fminf(src[a],src[b]);
            if (lo<1.5f || lo>55 || fabsf(src[a]-src[b])>.12f+.032f*lo) continue;
            if (deltaRGB(rgb[a],rgb[b])>3*42*42) continue;
            best=da+db;
            dest[i]=best/(db/src[a]+da/src[b]);
            dst[i]=mixRGB(rgb[a],rgb[b],float(da)/best);
        }
        if (best<=2*radius) { atomicAdd(counts+2,1);return; }
    }
    atomicAdd(counts,1);
}

struct SkyRig { float project[6][9]; int count,width,height; };

__global__ void skyPixels(MeshView v,SkyRig sky,const GridVertex* vertices,const unsigned char* pixels,
        const float* z,const float* limit,uchar3* img,int* counts) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=v.width*v.height || validZ(z[i]) || (limit && limit[i]<1.e20f)) return;
    const float x=(i%v.width-(v.width-1)*.5f)/v.focal,y=((v.height-1)*.5f-i/v.width)/v.focal;
    float ray[3];
    for (int j=0;j<3;++j) ray[j]=v.axes[j+6]+x*v.axes[j]+y*v.axes[j+3];
    if (ray[2]<0) return;
    float best=0;
    int loc=-1;
    for (int k=0;k<sky.count;++k) {
        float p[3]{};
        for (int r=0;r<3;++r) for (int j=0;j<3;++j) p[r]+=sky.project[k][3*r+j]*ray[j];
        if (p[2]<=best) continue;
        float u=p[0]/p[2],t=p[1]/p[2];
        if (!(u>=0 && t>=0 && u<sky.width*4 && t<sky.height*4)) continue;
        if (vertices[(k*sky.height+int(t)/4)*sky.width+int(u)/4].pad!=9) continue;
        loc=(k*sky.height*4+int(t))*sky.width*4+int(u);
        best=p[2];
    }
    if (loc>=0) {
        img[i]=reinterpret_cast<const uchar3*>(pixels)[loc];
        atomicAdd(counts+3,1);
    }
}

// Push-pull colour reconstruction for remaining unsupported pixels. Bias
// toward the background at silhouettes and never issue a synthetic depth.
__global__ void reduceColor(int w,int h,const uchar3* rgb,const float* z,
                            const float4* fine,float4* coarse) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x,cols=(w+1)/2;
    if (i>=cols*((h+1)/2)) return;
    int x=(i%cols)*2,y=(i/cols)*2;
    float4 a{};
    for (int r=y;r<min(y+2,h);++r) for (int c=x;c<min(x+2,w);++c) {
        int j=r*w+c;
        if (fine) {
            const auto b=fine[j];
            a.x+=b.x;a.y+=b.y;a.z+=b.z;a.w+=b.w;
        } else if (validZ(z[j])) {
            const float d=fminf(z[j],35.f),weight=d*d*d;
            a.x+=rgb[j].x*weight;a.y+=rgb[j].y*weight;a.z+=rgb[j].z*weight;a.w+=weight;
        }
    }
    coarse[i]=make_float4(.25f*a.x,.25f*a.y,.25f*a.z,.25f*a.w);
}

__global__ void expandColor(int w,int h,float4* fine,const float4* coarse,
                            uchar3* rgb,const float* z) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=w*h || (rgb && validZ(z[i]))) return;
    int x=i%w,y=i/w,W=(w+1)/2,H=(h+1)/2;
    int x1=x/2,y1=y/2,x2=min(W-1,max(0,x1+((x&1)?1:-1))),y2=min(H-1,max(0,y1+((y&1)?1:-1)));
    const float4 a=coarse[y1*W+x1],b=coarse[y1*W+x2],c=coarse[y2*W+x1],d=coarse[y2*W+x2];
    float4 v=make_float4(9*a.x+3*(b.x+c.x)+d.x,9*a.y+3*(b.y+c.y)+d.y,
                         9*a.z+3*(b.z+c.z)+d.z,9*a.w+3*(b.w+c.w)+d.w);
    if (fine) {
        const float4 f=fine[i];
        fine[i]=make_float4(.65f*f.x+(.35f/16)*v.x,.65f*f.y+(.35f/16)*v.y,
                            .65f*f.z+(.35f/16)*v.z,.65f*f.w+(.35f/16)*v.w);
    } else if (v.w>0) rgb[i]=make_uchar3(channel(v.x/v.w),channel(v.y/v.w),channel(v.z/v.w));
}

__global__ void sharpenDisplay(int w,int h,const uchar3* in,uchar3* out) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=w*h) return;
    auto a=in[i];
    if (i%w>=2 && i%w<w-2 && i/w>=2 && i/w<h-2) {
        int b=0,g=0,r=0;
        for (int k=0;k<8;++k) {
            auto c=in[neighbor(i%w,i/w,w,h,k,2)];
            b+=c.x;g+=c.y;r+=c.z;
        }
        a=make_uchar3(channel(a.x+.11f*(a.x-.125f*b)),channel(a.y+.11f*(a.y-.125f*g)),
                      channel(a.z+.11f*(a.z-.125f*r)));
    }
    out[i]=a;
}

class ResidentDisplay final:public DisplayDevice {
    Workspace live_,past_;
    // Three prior views at most. Only save directly rasterized depth, so a
    // recovered pixel can never seed a second warp.
    static constexpr int slots=5;
    Buffer<float> mask_,observed_,clean_,saved_[slots];
    Buffer<uchar3> rgb_[slots],color_,output_;
    Buffer<Fragment> forward_;
    Buffer<float4> pyramid_[16];
    Buffer<int> counts_;
    int prev_=0,source_=-1;
    uint64_t frame_=0;
    int64_t sample_us_=0;
    int available_=0;
    MeshView views_[slots]{};
    uint64_t frames_[slots]{};

    static bool validTexture(const TextureInput& a) {
        if (a.cameras<1 || a.cameras>6 || !a.grids ||
            a.width<2 || a.width>4096 || a.height<2 || a.height>4096 ||
            int64_t(a.width)*a.height*a.cameras>40000000 ||
            a.road_width<0 || a.road_width>8192 || a.road_height<0 || a.road_height>8192 ||
            ((a.road_width || a.road_height) && (!a.road || a.road_width<2 || a.road_height<2)))
            return false;
        for (int k=0;k<a.cameras;++k)
            if (!a.grids[k] || (a.pixels && !a.pixels[k])) return false;
        return true;
    }

    bool draw(Workspace& b,const MeshView& view,const TextureInput& texture,
              uint64_t key,const Splat* splats=nullptr,size_t count=0) {
        if (!b.stream && cudaStreamCreateWithFlags(&b.stream,cudaStreamNonBlocking)!=cudaSuccess)
            return false;
        const bool upload=!key || b.cached_id!=key;
        b.cached_id=0;
        if (!b.draw(splats,count,view,&texture,upload,nullptr,nullptr,nullptr)) return false;
        b.cached_id=key;
        return true;
    }
    static TemporalWarp transform(const MeshView& a,const MeshView& b,float& motion,float& cosine) {
        TemporalWarp warp{};
        warp.focal=b.focal;
        motion=cosine=0;
        for(int j=0;j<3;++j) {
            float t=a.eye[j]-b.eye[j];
            motion+=t*t;
            cosine+=a.axes[6+j]*b.axes[6+j];
            for(int k=0;k<3;++k) {
                float r=b.axes[k*3+j];
                warp.t[k]+=r*t;
                warp.dx[k]+=r*a.axes[j]/a.focal;
                warp.dy[k]-=r*a.axes[j+3]/a.focal;
                warp.first[k]+=r*a.axes[6+j];
            }
        }
        for(int k=0;k<3;++k)
            warp.first[k]-=.5f*((a.width-1)*warp.dx[k]+(a.height-1)*warp.dy[k]);
        return warp;
    }
public:
    bool render(const DisplayBatch& t,unsigned char* bgr,float* depth,DisplayStats& stats) override {
        const auto& v=t.camera;
        const int w=v.width,h=v.height;
        const bool hasPast=t.past.cameras>0;
        if (w<2 || h<2 || w>8192 || h>8192 || !(v.focal>0) || !depth || !bgr ||
            t.count>10000000 || (t.count && !t.points) || !validTexture(t.live) ||
            t.past.cameras<0 || (hasPast && !validTexture(t.past)) ||
            t.sky_count<0 || t.sky_count>t.live.cameras) return false;
        const int n=w*h,blocks=(n+255)/256;
        const int next=(prev_+1)%slots;
        const auto& old_=views_[prev_];
        float motion,cosine;
        auto warp=transform(v,old_,motion,cosine);
        const bool blend=t.temporal && available_ && source_==t.pose_source &&
            t.sample_us>=sample_us_ && uint64_t(t.sample_us)-uint64_t(sample_us_)<=750000 &&
            frame_<=t.frame && t.frame-frame_<=1 &&
            w==old_.width && h==old_.height && motion<9 && cosine>.97f &&
            fabsf(old_.focal-v.focal)<v.focal*.07f;
        if (!observed_.resize(n) || !clean_.resize(n) || !saved_[next].resize(n) ||
            !rgb_[next].resize(n) || !color_.resize(n) || !output_.resize(n) ||
            (t.limit && !mask_.resize(n)) || !forward_.resize(n) || !counts_.resize(4))
            return false;
        static_assert(sizeof(DisplayStats)==4*sizeof(int));
        bool ok=draw(live_,v,t.live,t.id,t.points,t.count);
        auto stream=live_.stream;
        if (ok && hasPast) ok=draw(past_,v,t.past,t.history_id);
        if (ok && t.limit)
            ok=cudaMemcpyAsync(mask_.ptr,t.limit,n*sizeof(float),cudaMemcpyHostToDevice,stream)==cudaSuccess;
        const auto limit=t.limit?mask_.ptr:nullptr;
        if (ok) {
            cleanDepth<<<blocks,256,0,stream>>>(live_.depth.ptr,observed_.ptr,live_.mask.ptr,limit,w,h);
            ok=cudaMemsetAsync(counts_.ptr,0,4*sizeof(int),stream)==cudaSuccess;
        }
        if (ok && blend) {
            ok=cudaMemsetAsync(forward_.ptr,0xff,n*sizeof(Fragment),stream)==cudaSuccess;
            for (int k=0;k<available_;++k) {
                const int p=(prev_-k+slots)%slots;
                if (k && frames_[p]==frames_[(p+1)%slots]) continue;
                if (k) {
                    float distance,dot;
                    transform(v,views_[p],distance,dot);
                    if (distance>25.f || dot<.95f) break;
                }
                forwardHistory<<<blocks,256,0,stream>>>(views_[p],v,saved_[p].ptr,rgb_[p].ptr,forward_.ptr);
            }
        }
        // Geometry, current and historical surfaces are now in the same lens.
        if (hasPast && past_.stream && cudaStreamSynchronize(past_.stream)!=cudaSuccess) ok=false;
        if (ok) {
            combineSurfaces<<<blocks,256,0,stream>>>(w,h,observed_.ptr,live_.image.ptr,
                hasPast?past_.depth.ptr:nullptr,hasPast?past_.image.ptr:nullptr,limit,
                blend?forward_.ptr:nullptr,clean_.ptr,color_.ptr,saved_[next].ptr,counts_.ptr);
            bracketSurfaces<<<blocks,256,0,stream>>>(w,h,clean_.ptr,color_.ptr,limit,live_.depth.ptr,
                                                       rgb_[next].ptr,counts_.ptr);
            if (blend)
                resolveTemporal<<<blocks,256,0,stream>>>(warp,w,h,true,frame_!=t.frame,
                    rgb_[prev_].ptr,saved_[prev_].ptr,rgb_[next].ptr,saved_[next].ptr,nullptr,true);
            int widths[16]={w},heights[16]={h},level=0;
            while (ok && (widths[level]>1 || heights[level]>1)) {
                const int x=widths[level],y=heights[level];
                widths[++level]=(x+1)/2;
                heights[level]=(y+1)/2;
                const int size=widths[level]*heights[level];
                if (!(ok=pyramid_[level].resize(size))) break;
                reduceColor<<<(size+255)/256,256,0,stream>>>(x,y,rgb_[next].ptr,live_.depth.ptr,
                    level==1?nullptr:pyramid_[level-1].ptr,pyramid_[level].ptr);
            }
            while (ok && level>0) {
                --level;
                const int x=widths[level],y=heights[level];
                expandColor<<<(x*y+255)/256,256,0,stream>>>(x,y,level?pyramid_[level].ptr:nullptr,
                    pyramid_[level+1].ptr,level?nullptr:rgb_[next].ptr,live_.depth.ptr);
            }
            if (t.sky_count && t.live.pixels) {
                SkyRig sky{};
                sky.count=t.sky_count; sky.width=t.live.width; sky.height=t.live.height;
                for (int k=0;k<sky.count;++k) for (int j=0;j<9;++j) sky.project[k][j]=t.sky[k][j];
                skyPixels<<<blocks,256,0,stream>>>(v,sky,live_.vertices.ptr,live_.source.ptr,
                    live_.depth.ptr,limit,rgb_[next].ptr,counts_.ptr);
            }
            sharpenDisplay<<<blocks,256,0,stream>>>(w,h,rgb_[next].ptr,output_.ptr);
            ok=ok && cudaGetLastError()==cudaSuccess && (!t.live.timings || live_.mark(4)) &&
                cudaMemcpyAsync(&stats,counts_.ptr,sizeof(stats),cudaMemcpyDeviceToHost,stream)==cudaSuccess &&
                cudaMemcpyAsync(bgr,output_.ptr,n*sizeof(uchar3),cudaMemcpyDeviceToHost,stream)==cudaSuccess &&
                cudaMemcpyAsync(depth,live_.depth.ptr,n*sizeof(float),cudaMemcpyDeviceToHost,stream)==cudaSuccess &&
                (!t.live.timings || live_.mark(3));
        }
        if (stream && cudaStreamSynchronize(stream)!=cudaSuccess) ok=false;
        if (!ok) { live_.cached_id=past_.cached_id=0; available_=0; return false; }
        if (t.live.timings && !live_.timings(*t.live.timings,true)) return false;
        available_=!t.temporal ? 0 : blend ? min(slots-1,available_+1) : 1;
        prev_=next; views_[next]=v; frames_[next]=t.frame; sample_us_=t.sample_us;
        source_=t.pose_source; frame_=t.frame;
        return true;
    }
};
