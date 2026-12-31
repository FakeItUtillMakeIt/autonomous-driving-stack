#pragma once

// RVVT0001 stores each calibrated projection in the vehicle's rigid local frame.
// RVVT0002 adds optional vehicle-local convex planes for continuous lookup.
// The source camera is at the exposure time, independent of playback or live shifts.
struct VehiclePhoto {
    unsigned actor,frame,width,height,offset;
    float projection[12],eye[3],focal;
    Pose source;
};
struct TexturePixel {
    unsigned char b,g,r,confidence;
    unsigned short depthMm;
};
static_assert(sizeof(VehiclePhoto)==112 && sizeof(TexturePixel)==6);

struct PanelView {
    Pose relative;
    int track;
    float parallax;
};
struct PanelHistory {
    PanelView* now;
    const PanelView* last;
    unsigned* hits;
    const unsigned* previous;
    uchar3* filtered;
    History old;
};

class VehicleAtlas {
public:
    Buffer<VehiclePhoto> photos;
    Buffer<TexturePixel> pixels;
    Buffer<uint2> spans;
    Buffer<uint2> panels;
    Buffer<float4> planes;
    Buffer<PanelView> bodies[2];
    Buffer<unsigned> hits[2];
    Buffer<ActorShift> shifts;
    unsigned panelCount=0;

    void load(const std::string& path,const std::vector<uint64_t>& times,
              const std::vector<unsigned char>& types,unsigned count,const Pose* poses) {
        std::ifstream file(path,std::ios::binary|std::ios::ate);
        file.exceptions(std::ios::badbit|std::ios::failbit);
        const uint64_t size=file.tellg();
        file.seekg(0);
        char magic[8];
        unsigned dims[5];
        file.read(magic,8);
        file.read(reinterpret_cast<char*>(dims),sizeof(dims));
        const unsigned views=dims[3],texels=dims[4];
        const bool fitted=!std::memcmp(magic,"RVVT0002",8);
        unsigned groups=0,sides=0;
        if(fitted) {
            file.read(reinterpret_cast<char*>(&groups),4);
            file.read(reinterpret_cast<char*>(&sides),4);
            if(!groups || groups>views || groups>=types.size() || sides<6 || sides>256)
                throw std::runtime_error("Invalid vehicle panel dimensions");
        }
        const uint64_t extra=fitted ? 8+groups*(4+sizeof(float4)*sides) : 0;
        if((!fitted && std::memcmp(magic,"RVVT0001",8)) || types.empty() || dims[0]!=times.size() ||
           dims[1]!=types.size() || dims[2]!=count || !views || views>16384 || !texels ||
           texels>32000000 || size!=28+8*times.size()+views*sizeof(VehiclePhoto)+texels*sizeof(TexturePixel)+extra)
            throw std::runtime_error("Invalid vehicle texture header");
        std::vector<uint64_t> clock(times.size());
        file.read(reinterpret_cast<char*>(clock.data()),clock.size()*8);
        if(clock!=times) throw std::runtime_error("Vehicle texture capture mismatch");
        std::vector<VehiclePhoto> data(views);
        file.read(reinterpret_cast<char*>(data.data()),data.size()*sizeof(VehiclePhoto));
        std::vector<uint2> ranges(types.size(),uint2{});
        unsigned offset=0;
        for(unsigned i=0;i<views;++i) {
            const auto& p=data[i];
            if(p.actor>=types.size() || types[p.actor]!=1 || p.frame>=times.size() ||
               (i && p.actor<data[i-1].actor) || p.width<2 || p.height<2 ||
               p.width>1600 || p.height>900 || p.offset!=offset || p.width*p.height>texels-offset ||
               !(p.focal>0 && p.focal<10000))
                throw std::runtime_error("Invalid vehicle texture patch");
            for(float v:p.projection) if(!std::isfinite(v))
                throw std::runtime_error("Invalid vehicle texture projection");
            for(float v:p.eye) if(!std::isfinite(v))
                throw std::runtime_error("Invalid vehicle texture camera");
            Pose pose;
            check(cudaMemcpy(&pose,poses+size_t(p.frame)*types.size()+p.actor,sizeof(Pose),cudaMemcpyDeviceToHost));
            if(std::memcmp(&p.source,&pose,sizeof(Pose)))
                throw std::runtime_error("Vehicle texture pose mismatch");
            auto& r=ranges[p.actor];
            if(!r.y) r.x=i;
            if(++r.y>24) throw std::runtime_error("Too many vehicle texture views");
            offset+=p.width*p.height;
        }
        if(offset!=texels) throw std::runtime_error("Invalid vehicle texture size");
        photos.reserve(views);
        spans.reserve(ranges.size());
        check(cudaMemcpy(photos.ptr,data.data(),views*sizeof(VehiclePhoto),cudaMemcpyHostToDevice));
        check(cudaMemcpy(spans.ptr,ranges.data(),ranges.size()*sizeof(uint2),cudaMemcpyHostToDevice));
        pixels.read(file,texels);
        if(fitted) {
            std::vector<uint2> index(types.size(),uint2{});
            std::vector<float4> data(groups*sides);
            for(unsigned k=0;k<groups;++k) {
                unsigned id;
                file.read(reinterpret_cast<char*>(&id),4);
                if(id>=types.size() || !ranges[id].y || index[id].y)
                    throw std::runtime_error("Invalid vehicle panel owner");
                index[id]={k*sides,sides};
                file.read(reinterpret_cast<char*>(data.data()+k*sides),sides*sizeof(float4));
            }
            for(auto p:data) {
                const float n=p.x*p.x+p.y*p.y+p.z*p.z;
                if(!(n>.999f && n<1.001f && std::abs(p.w)<10))
                    throw std::runtime_error("Invalid vehicle panel plane");
            }
            panels.reserve(index.size());
            planes.reserve(data.size());
            panelCount=groups;
            check(cudaMemcpy(panels.ptr,index.data(),index.size()*sizeof(uint2),cudaMemcpyHostToDevice));
            check(cudaMemcpy(planes.ptr,data.data(),data.size()*sizeof(float4),cudaMemcpyHostToDevice));
        }
    }
};

__device__ float3 localPoint(Pose p,float3 point) {
    return rotated(p,{point.x-p.x,point.y-p.y,point.z-p.z},-1.f);
}

// Only use taps belonging to the visible surface in this particular exposure.
__device__ float vehicleSample(const VehiclePhoto& photo,const TexturePixel* pixels,
                               float3 point,float3 direction,float scale,float3& color,float panel) {
    const auto* p=photo.projection;
    const float d=p[8]*point.x+p[9]*point.y+p[10]*point.z+p[11];
    if(!(d>.5f && d<60)) return 0;
    const float u=(p[0]*point.x+p[1]*point.y+p[2]*point.z+p[3])/d-.5f;
    const float v=(p[4]*point.x+p[5]*point.y+p[6]*point.z+p[7])/d-.5f;
    if(!(u>=0 && u<photo.width-1 && v>=0 && v<photo.height-1)) return 0;
    const float3 q={point.x-photo.eye[0],point.y-photo.eye[1],point.z-photo.eye[2]};
    const float cosine=(q.x*direction.x+q.y*direction.y+q.z*direction.z)*
                       rsqrtf(q.x*q.x+q.y*q.y+q.z*q.z);
    if(!(cosine>.48f)) return 0;
    const auto* base=pixels+photo.offset+unsigned(v)*photo.width+unsigned(u);
    const float dx=u-int(u),dy=v-int(v);
    const float tolerance=.23f+.012f*d;
    float mass=0;
    float3 sum{};
    #pragma unroll
    for(int j=0;j<4;++j) {
        const auto t=base[(j&1)+(j>>1)*photo.width];
        const float match=sat(1.5f-fabsf(t.depthMm*.001f-d)/tolerance);
        const float w=(j&1 ? dx : 1-dx)*(j&2 ? dy : 1-dy)*match*(t.confidence/255.f);
        sum=plus(sum,{float(t.b),float(t.g),float(t.r)},w);
        mass+=w;
    }
    if(mass<.12f) return 0;
    color=times3(sum,1/mass);
    // Prefer smaller parallax. Differences in the fitted depth cause much
    // larger pixel displacements for a nearby, oblique source camera.
    const float angularError=(1.f-fminf(cosine,1.f))*photo.focal/d;
    const float alignment=sat((cosine-.48f)*2.5f)*(.39f+.61f/(1+.32f*angularError));
    // Recover small features lost during bilinear filtering within one surface.
    if(mass>.6f && u>=2 && v>=2 && u+3<photo.width && v+3<photo.height) {
        const int stride=int(photo.width);
        const int offsets[]={-2,2,-2*stride,2*stride};
        float3 mean{};
        float taps=0;
        const auto* center=base+(dy>.5f ? stride : 0)+(dx>.5f);
        for(int j=0;j<4;++j) {
            const auto t=center[offsets[j]];
            if(t.confidence<140 || fabsf(.001f*t.depthMm-d)>tolerance) continue;
            mean=plus(mean,{float(t.b),float(t.g),float(t.r)},1);
            taps+=1;
        }
        if(taps==4) {
            const auto high=plus(color,mean,-.25f);
            const float peak=fmaxf(fabsf(high.x),fmaxf(fabsf(high.y),fabsf(high.z)));
            color=plus(color,high,fminf(.38f,9.f/fmaxf(peak,1.f)));
        }
    }
    const float original=alignment*(.4f+.6f*sat(photo.focal*scale/d));
    const float sharp=(.15f+.85f*fminf(1.2f,photo.focal*scale/d))*
                       rsqrtf(1+28*fmaxf(0.f,1-cosine));
    return mass*(original+panel*(sharp-original));
}

// Clip a ray in the actor's rigid frame. Use the entry only to address
// observed colours. The Gaussian depth and silhouette remain authoritative.
__device__ float bodyIntersection(float3 eye,float3 ray,uint2 span,const float4* planes,float& depth,
                                  float parallax) {
    float enter=0,leave=1.e10f;
    for(unsigned j=span.x;j<span.x+span.y;++j) {
        const auto n=planes[j];
        const float distance=n.w-(n.x*eye.x+n.y*eye.y+n.z*eye.z);
        const float slope=n.x*ray.x+n.y*ray.y+n.z*ray.z;
        if(slope<-.0001f) enter=fmaxf(enter,distance/slope);
        else if(slope>.0001f) leave=fminf(leave,distance/slope);
        else if(distance<0) return 0;
    }
    if(!(enter>1 && leave>enter && leave<1.e10f)) return 0;
    const float w=parallax*sat((leave-enter)/.18f)*sat((.98f-fabsf(enter-depth))/.55f);
    depth+=w*(enter-depth);
    return w;
}

// Close to a source ray the measured Gaussian depth resolves small concave
// details. At a wider baseline its local noise distorts the whole body panel.
// Use one view-dependent transition per instance to avoid seams on a door.
__device__ float bodyParallax(float3 eye,uint2 span,const VehiclePhoto* photos) {
    const float distance=sqrtf(eye.x*eye.x+eye.y*eye.y+eye.z*eye.z);
    if(distance<3) return 0;
    float closest=0;
    for(unsigned j=span.x;j<span.x+span.y;++j) {
        const auto* p=photos[j].eye;
        const float inv=rsqrtf(fmaxf(.01f,p[0]*p[0]+p[1]*p[1]+p[2]*p[2]));
        closest=fmaxf(closest,inv*(eye.x*p[0]+eye.y*p[1]+eye.z*p[2]));
    }
    const float x=sat((1-closest/distance)*115);
    return x*x*(3-2*x)*sat((distance-3)/5);
}

// Express each rigid pose relative to the displayed eye. Static map height
// corrections must never enter the motion of the vehicle itself.
__global__ void preparePanels(MeshView m,unsigned tracks,const Pose* poses,const Pose* adjacent,
                              float fraction,const uint2* spans,const VehiclePhoto* photos,
                              const uint2* panels,const ActorShift* live,PanelView* out) {
    const unsigned id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=tracks || !panels[id].y) return;
    Pose p=adjacent ? blendPose(poses[id],adjacent[id],fraction) : poses[id];
    const float3 eye=localPoint(p,{m.eye[0],m.eye[1],m.eye[2]});
    p.x-=m.eye[0]; p.y-=m.eye[1]; p.z-=m.eye[2];
    const auto span=panels[id];
    out[span.x/span.y]={p,live ? live[id].track : int(id),bodyParallax(eye,spans[id],photos)};
}

__device__ float3 panelHistory(const PanelHistory& h,unsigned id,float3 point,float3 color) {
    const auto last=h.last[id];
    if(last.track<0 || last.track!=h.now[id].track) return color;
    const auto& p=last.relative;
    const auto& q=h.now[id].relative;
    if(fabsf(p.w*q.w+p.i*q.i+p.j*q.j+p.k*q.k)<.98f) return color;
    const auto v=plus(rotated(p,point),{p.x,p.y,p.z},1);
    const auto& m=h.old.view;
    const auto* a=m.axes;
    const float d=a[6]*v.x+a[7]*v.y+a[8]*v.z;
    if(!(d>1 && d<48)) return color;
    const float x=(m.width-1)*.5f+m.focal*(a[0]*v.x+a[1]*v.y+a[2]*v.z)/d;
    const float y=(m.height-1)*.5f-m.focal*(a[3]*v.x+a[4]*v.y+a[5]*v.z)/d;
    if(!(x>=0 && x<m.width-1 && y>=0 && y<m.height-1)) return color;
    float3 sum{};
    float total=0;
    for(int k=0;k<4;++k) {
        const int j=(int(y)+(k>>1))*m.width+int(x)+(k&1);
        const unsigned hit=h.previous[j];
        if((hit>>16)!=id+1) continue;
        const float dz=fabsf((hit&65535)*.001f-d);
        const float w=(k&1 ? x-int(x) : 1-(x-int(x)))*(k&2 ? y-int(y) : 1-(y-int(y)))*
                      sat(1.5f-dz/(.08f+.008f*d));
        sum=plus(sum,toFloat(h.old.colors[j]),w);
        total+=w;
    }
    if(total<.55f) return color;
    const auto past=times3(sum,1/total);
    const float blend=.63f*total*sat((64-diff(past,color))/42);
    return plus(times3(color,1-blend),past,blend);
}

// Smooth depth only for texture lookup. Symmetric inverse-depth pairs preserve
// sloped panels and never borrow from the background or a different instance.
__device__ float panelDepth(MeshView m,int i,const unsigned* owners,const float* depth) {
    const float z=depth[i];
    const int step=min(5,max(1,int(.045f*m.focal/z)));
    const int x=i%m.width,y=i/m.width;
    if(x<2*step || x>=m.width-2*step || y<2*step || y>=m.height-2*step) return z;
    const float inv=1/z;
    float sum=inv,weight=1;
    for(int v=0;v<=2;++v) for(int u=(v ? -2 : 1);u<=2;++u) {
        const int offset=step*(v*m.width+u);
        if(owners[i-offset]!=owners[i] || owners[i+offset]!=owners[i]) continue;
        const float a=depth[i-offset],b=depth[i+offset];
        if(fabsf(z-a)>.36f || fabsf(z-b)>.36f) continue;
        const float mid=(1/a+1/b)*.5f;
        const float w=sat(1.5f-fabsf(1-z*mid)*z/.14f);
        sum+=mid*w;
        weight+=w;
    }
    return weight/sum;
}

__global__ void vehiclePass(MeshView m,const unsigned* owners,const float* depth,
                            const Pose* poses,const Pose* adjacent,float fraction,
                            const uint2* spans,const VehiclePhoto* photos,
                            const TexturePixel* pixels,uchar3* image,const uint2* panels,const float4* planes,
                            PanelHistory history) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=m.width*m.height) return;
    if(history.hits) history.hits[i]=0;
    const unsigned actor=owners[i];
    if(!actor || actor==~0u || !spans[actor].y) return;
    const auto r=spans[actor];
    if(!(depth[i]>1 && depth[i]<48)) return;
    float z=panelDepth(m,i,owners,depth);
    const Pose pose=adjacent ? blendPose(poses[actor],adjacent[actor],fraction) : poses[actor];
    const float x=(i%m.width+.5f-m.width*.5f)/m.focal;
    const float y=(m.height*.5f-i/m.width-.5f)/m.focal;
    const auto* a=m.axes;
    const float3 ray=rotated(pose,{a[6]+a[0]*x+a[3]*y,a[7]+a[1]*x+a[4]*y,a[8]+a[2]*x+a[5]*y},-1);
    const float3 eye=localPoint(pose,{m.eye[0],m.eye[1],m.eye[2]});
    const auto span=panels ? panels[actor] : uint2{};
    const unsigned id=span.y ? span.x/span.y : 0;
    const float panel=span.y ? bodyIntersection(eye,ray,span,planes,z,history.now[id].parallax) : 0;
    const float3 point=plus(eye,ray,z);
    const float3 direction=times3(ray,rsqrtf(1+x*x+y*y));
    const float3 original=toFloat(image[i]);
    float3 sum{};
    float total=0,best=0,energy=0,squared=0;
    for(unsigned k=r.x;k<r.x+r.y;++k) {
        float3 color;
        float score=vehicleSample(photos[k],pixels,point,direction,z/m.focal,color,panel);
        if(score<=0) continue;
        score*=sat((106+84*panel-diff(original,color))/72);
        const float weight=score*score*score*score*(1-panel+panel*score*score);
        sum=plus(sum,color,weight);
        energy+=weight*(color.x*color.x+2*color.y*color.y+color.z*color.z);
        squared+=weight*weight;
        total+=weight;
        best=fmaxf(best,score);
    }
    if(total>1.e-6f) {
        const auto sample=times3(sum,1/total);
        // A single weak view or conflicting reflections should not replace the
        // trained color. Effective sample size is insensitive to the weight scale.
        const float variance=.25f*(energy/total-sample.x*sample.x-2*sample.y*sample.y-sample.z*sample.z);
        const float support=sat(total*total/squared-1.f);
        const float agreement=1.f/(1.f+fmaxf(0,variance)/256.f);
        const float trust=.36f+(.32f+.32f*support)*agreement;
        float weight=trust*.815f*sat(1.65f*best)*fminf(1.f,35.f/fmaxf(1,diff(original,sample)));
        const float shift=diff(original,sample);
        const float resolved=(.64f+.18f*agreement+.11f*support)*sat(3.8f*best)*sat((155-shift)/75);
        weight+=panel*(resolved-weight);
        float3 color=plus(times3(original,1-weight),sample,weight);
        if(span.y && history.hits) {
            // Pack the compact panel index and millimetre lookup depth.
            history.hits[i]=((id+1)<<16)|unsigned(z*1000+.5f);
            if(history.last) history.filtered[i]=toByte(panelHistory(history,id,point,color));
        }
        image[i]=toByte(color);
    }
}
