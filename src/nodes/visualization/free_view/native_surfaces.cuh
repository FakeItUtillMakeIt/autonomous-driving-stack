#pragma once

// A calibrated keyframe is addressed in the LiDAR-aligned static map, not
// in the local coordinates of a traffic participant or the active scan.
struct MapPhoto {
    unsigned frame;
    float p[12],eye[3],focal;
};
struct Facade {
    float3 origin,normal,u,v;
    unsigned width,height,offset;
};
static_assert(sizeof(MapPhoto)==68 && sizeof(Facade)==60);
struct SurfaceViews {
    static constexpr unsigned maxViews=18,maxDistant=34;
    unsigned count,width,height;
    const MapPhoto* photos;
    const TexturePixel* pixels;
    unsigned index[maxDistant],distant;
    unsigned cols,rows,sub;
    const float* elevations;
    const uchar4* ground;
    unsigned walls;
    const Facade* facades;
    const uchar4* detail;
    float novelty;
    float x,y,step;
};

class SurfaceAtlas {
    SurfaceViews data{};
    std::vector<MapPhoto> views;
    Buffer<MapPhoto> photos;
    Buffer<TexturePixel> pixels;
    Buffer<float> elevations;
    Buffer<uchar4> ground;
    Buffer<Facade> facades;
    Buffer<uchar4> detail;
public:
    bool enabled() const {return !views.empty();}

    void load(const std::string& path,const std::vector<uint64_t>& times,
              const std::vector<float>& staticZ,unsigned count) {
        std::ifstream file(path,std::ios::binary|std::ios::ate);
        file.exceptions(std::ios::badbit|std::ios::failbit);
        const uint64_t size=file.tellg();
        file.seekg(0);
        char magic[8];
        unsigned dims[10];
        float map[3];
        file.read(magic,8);
        file.read(reinterpret_cast<char*>(dims),sizeof(dims));
        file.read(reinterpret_cast<char*>(map),sizeof(map));
        const unsigned n=dims[2];
        if(std::memcmp(magic,"RVST0001",8) || staticZ.size()!=times.size() ||
           dims[0]!=times.size() || dims[1]!=count || !n || n>288 ||
           dims[3]<2 || dims[4]<2 || dims[3]>800 || dims[4]>450 ||
           dims[5]<2 || dims[6]<2 || uint64_t(dims[5])*dims[6]>8000000 ||
           !dims[7] || dims[7]>10 || uint64_t(dims[5])*dims[6]*dims[7]*dims[7]>32000000 ||
           dims[8]>24 || dims[9]>12000000 ||
           !std::isfinite(map[0]) || !std::isfinite(map[1]) || !(map[2]>.01f && map[2]<=1))
            throw std::runtime_error("Invalid static texture header or missing aligned scene");
        const size_t cells=dims[5]*dims[6],texels=n*dims[3]*dims[4];
        const size_t samples=cells*dims[7]*dims[7];
        if(size!=60+12*times.size()+cells*4+n*sizeof(MapPhoto)+texels*sizeof(TexturePixel)+
                 samples*4+dims[8]*sizeof(Facade)+dims[9]*4)
            throw std::runtime_error("Invalid static texture file size");
        std::vector<uint64_t> clock(times.size());
        std::vector<float> offsets(times.size());
        file.read(reinterpret_cast<char*>(clock.data()),clock.size()*8);
        file.read(reinterpret_cast<char*>(offsets.data()),offsets.size()*4);
        if(clock!=times) throw std::runtime_error("Static texture capture mismatch");
        for(size_t i=0;i<staticZ.size();++i)
            if(offsets[i]!=-staticZ[i]) throw std::runtime_error("Static texture elevation mismatch");
        elevations.read(file,cells);
        views.resize(n);
        file.read(reinterpret_cast<char*>(views.data()),n*sizeof(MapPhoto));
        for(const auto& v:views) {
            if(v.frame>=times.size() || !(v.focal>0 && v.focal<10000))
                throw std::runtime_error("Invalid static texture camera");
            for(float f:v.p) if(!std::isfinite(f)) throw std::runtime_error("Invalid static projection");
            for(float f:v.eye) if(!std::isfinite(f)) throw std::runtime_error("Invalid static optical center");
        }
        photos.reserve(n);
        check(cudaMemcpy(photos.ptr,views.data(),n*sizeof(MapPhoto),cudaMemcpyHostToDevice));
        pixels.read(file,texels);
        ground.read(file,samples);
        data.ground=ground.ptr; data.sub=dims[7];
        std::vector<Facade> walls(dims[8]);
        if(!walls.empty()) file.read(reinterpret_cast<char*>(walls.data()),walls.size()*sizeof(Facade));
        unsigned offset=0;
        for(const auto& wall:walls) {
            if(wall.width<2 || wall.height<2 || wall.offset!=offset || uint64_t(wall.width)*wall.height>dims[9]-offset)
                throw std::runtime_error("Invalid facade texture bounds");
            offset+=wall.width*wall.height;
            for(float3 axis:{wall.origin,wall.normal,wall.u,wall.v}) {
                if(!std::isfinite(axis.x) || !std::isfinite(axis.y) || !std::isfinite(axis.z))
                    throw std::runtime_error("Invalid facade coordinates");
            }
        }
        if(offset!=dims[9]) throw std::runtime_error("Invalid facade texture length");
        if(offset) {
            facades.reserve(walls.size());
            check(cudaMemcpy(facades.ptr,walls.data(),walls.size()*sizeof(Facade),cudaMemcpyHostToDevice));
            detail.read(file,offset);
            data.walls=dims[8]; data.facades=facades.ptr; data.detail=detail.ptr;
        }
        data.width=dims[3]; data.height=dims[4];
        data.cols=dims[5]; data.rows=dims[6];
        data.x=map[0]; data.y=map[1]; data.step=map[2];
        data.photos=photos.ptr; data.pixels=pixels.ptr; data.elevations=elevations.ptr;
    }

    SurfaceViews select(const MeshView& m) const {
        SurfaceViews result=data;
        result.novelty=1;
        std::vector<std::pair<float,unsigned>> choices,alongView;
        for(unsigned i=0;i<views.size();++i) {
            const auto& v=views[i];
            float center=0,aim=0;
            for(int j=0;j<3;++j) {
                const float difference=m.eye[j]-v.eye[j];
                center+=difference*difference;
                aim+=m.axes[6+j]*v.p[8+j];
            }
            if(aim>.71f && center<48*48) alongView.emplace_back(center+160*(1-aim),i);
            if(aim>-.05f && center<24*24) {
                choices.emplace_back(center+20*(1-aim),i);
                // Nearby optical centres can use the original lens response.
                // Prefer the common orthophoto once parallax becomes large.
                const float dz=m.eye[2]-v.eye[2];
                const float gap=.035f*center+.6f*dz*dz+1-aim;
                result.novelty=std::min(result.novelty,std::max(0.f,(gap-.18f)/1.3f));
            }
        }
        std::sort(choices.begin(),choices.end());
        for(const auto& c:choices) {
            if(result.count>=SurfaceViews::maxViews) break;
            result.index[result.count++]=c.second;
        }
        // A foreground occluder can mask the same direction in several
        // consecutive exposures. Use wider baselines only for distant rays.
        result.distant=result.count;
        std::sort(alongView.begin(),alongView.end());
        for(const auto& c:alongView) {
            if(result.distant>=SurfaceViews::maxDistant) break;
            if(std::find(result.index,result.index+result.count,c.second)==result.index+result.count)
                result.index[result.distant++]=c.second;
        }
        return result;
    }
};

__device__ bool elevation(const SurfaceViews& s,float3 world,float& z) {
    const float u=(world.x-s.x)/s.step,v=(world.y-s.y)/s.step;
    if(!(u>=0 && u<s.cols-1 && v>=0 && v<s.rows-1)) return false;
    const float* p=s.elevations+int(v)*s.cols+int(u);
    const float x=u-int(u),y=v-int(v);
    z=(1-y)*((1-x)*p[0]+x*p[1])+y*((1-x)*p[s.cols]+x*p[s.cols+1]);
    return isfinite(z);
}

__device__ float mapColor(const uchar4* image,unsigned w,unsigned h,float u,float v,float3& color) {
    if(!(u>=0 && u<w-1 && v>=0 && v<h-1)) return 0;
    const auto* tex=image+int(v)*w+int(u);
    const float x=u-int(u),y=v-int(v);
    float mass=0;
    float3 sum{};
    #pragma unroll
    for(int k=0;k<4;++k) {
        const auto t=tex[(k&1)+(k>>1)*w];
        const float a=(k&1 ? x : 1-x)*(k&2 ? y : 1-y)*(t.w/255.f);
        sum=plus(sum,{float(t.x),float(t.y),float(t.z)},a);
        mass+=a;
    }
    if(mass>0) color=times3(sum,1/mass);
    return mass;
}

__device__ float dot3(float3 a,float3 b) {
    return a.x*b.x+a.y*b.y+a.z*b.z;
}

// Reject any plane whose intersection disagrees with the visible surface.
// Signed distance alone would leak windows onto poles at grazing incidence.
__device__ float wallColor(const SurfaceViews& s,float3 point,float3 ray,float3& color) {
    float best=0;
    for(unsigned j=0;j<s.walls;++j) {
        const auto& wall=s.facades[j];
        const float incidence=-dot3(ray,wall.normal);
        if(incidence<.10f) continue;
        const float3 delta=plus(point,wall.origin,-1.f);
        const float residual=dot3(delta,wall.normal);
        if(residual<-.8f || residual>.42f) continue;
        const float dz=residual/incidence;
        if(dz< -1.6f || dz>.85f) continue;
        const auto hit=plus(delta,ray,dz);
        const float u=dot3(hit,wall.u),v=dot3(hit,wall.v);
        float3 sample{};
        float support=mapColor(s.detail+wall.offset,wall.width,wall.height,u,v,sample);
        support*=sat((.85f-dz)/.48f)*sat((1.6f+dz)/.88f);
        if(support<=best) continue;
        color=sample;
        best=support;
    }
    return best;
}

__device__ float groundIntersection(const SurfaceViews& s,float3 eye,float3 ray,float& depth) {
    if(ray.z>-.065f) return 0;
    float z=depth;
    const bool hole=depth>1.e20f;
    if(hole) {
        // A translucent patch can lack a display depth even on a measured
        // road. Trace from the local height grid for colour lookup only.
        float ground;
        if(ray.z>-.18f || !elevation(s,eye,ground)) return 0;
        z=(ground-eye.z)/ray.z;
    }
    if(!(z>1 && z<52)) return 0;
    for(int k=0;k<3;++k) {
        float ground;
        if(!elevation(s,plus(eye,ray,z),ground)) return 0;
        const float next=(ground-eye.z)/ray.z;
        if(!(next>1 && next<52) || (!hole && fabsf((depth-next)*ray.z)>.24f) ||
           (k==2 && fabsf((next-z)*ray.z)>.05f)) return 0;
        z=next;
    }
    if(hole) {depth=z; return 1;}
    const float alpha=sat((.24f-fabsf((depth-z)*ray.z))/.13f)*sat((52-z)/16)*sat((-.065f-ray.z)/.04f);
    depth+=alpha*(z-depth);
    return alpha;
}

// Interpolate only the photograph samples that saw the same surface.
// Unknown and far-only rays cannot supply near-surface color.
__device__ float surfaceSample(const SurfaceViews& s,unsigned j,float3 world,float3 direction,
                               float range,float pixelScale,float ground,bool distant,float3& sample) {
    const auto& photo=s.photos[j];
    const auto* p=photo.p;
    const float d=p[8]*world.x+p[9]*world.y+p[10]*world.z+p[11];
    if(!(d>1)) return 0;
    const float u=(p[0]*world.x+p[1]*world.y+p[2]*world.z+p[3])/d-.5f;
    const float v=(p[4]*world.x+p[5]*world.y+p[6]*world.z+p[7])/d-.5f;
    if(!(u>=0 && u<s.width-1 && v>=0 && v<s.height-1)) return 0;
    const float3 delta={world.x-photo.eye[0],world.y-photo.eye[1],world.z-photo.eye[2]};
    const float invDistance=rsqrtf(delta.x*delta.x+delta.y*delta.y+delta.z*delta.z);
    const float cosine=invDistance*(delta.x*direction.x+delta.y*direction.y+delta.z*direction.z);
    if(cosine<.54f-.45f*ground) return 0;
    const float tol=.18f+.025f*d+ground*(.18f+.03f*d);
    const auto* tex=s.pixels+(j*s.height+int(v))*s.width+int(u);
    const float x=u-int(u),y=v-int(v);
    float mass=0;
    float3 sum{};
    #pragma unroll
    for(int k=0;k<4;++k) {
        const auto t=tex[(k&1)+(k>>1)*s.width];
        const float z=t.depthMm*.001f;
        const float compatible=distant ? (t.depthMm==65535 ? 1.f : sat((z-42)/15)*sat((.01f-direction.z)/.04f)) :
            (t.depthMm==65535 ? 0.f : sat(1.6f-fabsf(z-d)/tol));
        const float weight=compatible*(k&1 ? x : 1-x)*(k&2 ? y : 1-y)*(t.confidence/255.f);
        sum=plus(sum,{float(t.b),float(t.g),float(t.r)},weight);
        mass+=weight;
    }
    if(mass<.15f) return 0;
    const float border=fminf(fminf(u,s.width-1-u),fminf(v,s.height-1-v));
    const float quality=sat(border/32)*mass;
    sample=times3(sum,1/mass);
    const float r=1/invDistance;
    const float b2=fmaxf(0,range*range+r*r-2*r*range*cosine);
    if(distant) {
        // Widen support at the horizon. City skylines higher in the image
        // need smaller baselines to retain vertical detail.
        const float elevation=sat((direction.z-.018f)*24);
        return quality*rsqrtf(1+(.002f+.013f*elevation)*b2+170*(1-cosine));
    }
    const float resolution=sat(pixelScale*photo.focal/d);
    const float alignment=rsqrtf(1+40*(1-cosine)+.12f*b2);
    const float weight=(.48f+.52f*resolution)*(.23f+.77f*alignment);
    const float road=(.55f+.45f*sat(-delta.z*invDistance*6))*(.55f+.45f*resolution)*(.38f+.62f*alignment);
    return quality*(weight+ground*(road-weight));
}

__global__ void surfacePass(MeshView m,SurfaceViews views,const float* depth,
                            const unsigned* owners,const unsigned char* transmission,
                            const MixedPixel* mixed,const uchar3* fallback,uchar3* pixels) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=m.width*m.height) return;
    const float x=(i%m.width+.5f-m.width*.5f)/m.focal;
    const float y=(m.height*.5f-i/m.width-.5f)/m.focal;
    const auto* a=m.axes;
    const float3 ray={a[6]+a[0]*x+a[3]*y,a[7]+a[1]*x+a[4]*y,a[8]+a[2]*x+a[5]*y};
    const float3 eye={m.eye[0],m.eye[1],m.eye[2]};
    const float3 direction=times3(ray,rsqrtf(1+x*x+y*y));
    const float len=sqrtf(1+x*x+y*y);
    float t=transmission[i]/255.f;
    float3 color=toFloat(pixels[i]);
    // Separate the premultiplied foreground at partial silhouettes. Rejecting
    // the entire pixel here would leave a hard border of untextured pavement.
    float3 front{};
    float remain=1,hit=depth[i];
    if(owners[i]==~0u && mixed[i].front.w<230) {
        const auto p=mixed[i];
        front={float(p.front.x),float(p.front.y),float(p.front.z)};
        remain=1-p.front.w/255.f;
        hit=p.staticDepth;
        t=sat(t/remain);
        color=times3(plus(color,front,-1),1/remain);
    }
    if((!owners[i] || remain<1) && hit>1 && (hit<55 || (hit>1.e20f && ray.z<-.18f))) {
        float z=hit<55 && !owners[i] ? panelDepth(m,i,owners,depth) : hit;
        const float ground=groundIntersection(views,eye,ray,z);
        if(z>=55) return;
        const float3 point=plus(eye,ray,z);
        float3 mapped{};
        float ortho=0;
        if(ground>0) {
            const float u=(point.x-views.x)*views.sub/views.step;
            const float v=(point.y-views.y)*views.sub/views.step;
            ortho=ground*mapColor(views.ground,views.cols*views.sub,views.rows*views.sub,u,v,mapped)*
                fmaxf(views.novelty,sat(t*4));
        } else if(views.walls) {
            ortho=wallColor(views,point,ray,mapped)*(.06f+.94f*views.novelty);
            ortho*=sat((150.f-diff(mapped,color))/70.f);
        }
        if(ortho>.99f) {
            pixels[i]=toByte(plus(front,mapped,remain));
            return;
        }
        float total=0,best=0;
        float3 sum{};
        const auto reference=times3(color,1/fmaxf(.3f,1-t));
        for(unsigned k=0;k<views.count;++k) {
            float3 sample;
            float score=surfaceSample(views,views.index[k],point,direction,z*len,z/m.focal,ground,false,sample);
            if(!(score>0)) continue;
            const float agree=sat((90.f+ground*15-diff(sample,reference))/70.f);
            score*=fmaxf(agree,ground*sat(t*4));
            const float w=score*score*score*score;
            const float weight=w*w;
            sum=plus(sum,sample,weight);
            total+=weight;
            best=fmaxf(best,score);
        }
        if(total>1.e-8f) {
            const auto mean=times3(sum,1/total);
            const float limit=(25+ground*(7+260*t))/fmaxf(1,diff(mean,color));
            const float blend=sat((.30f-t)/.19f);
            const float mix=(.68f+.11f*ground+.21f*sat(4*t))*(blend+(1-blend)*ground)*
                sat(best*(1.18f+ground*(.20f+3*t)))*sat(limit);
            color=plus(times3(color,1-mix),mean,mix*(1-t*(1-ground)));
            t*=1-ground*mix;
        }
        color=plus(times3(color,1-ortho),mapped,ortho);
        t*=1-ortho;
    }
    if(t>=.015f && transmission[i]>=4 && ray.z>-.16f) {
        const float range=ray.z<-.025f ? fmaxf(45.f,-3.5f/ray.z) : 140.f;
        const float3 point=plus(eye,ray,range);
        float total=0,best=0,support=0;
        float3 sum{},context{};
        for(unsigned k=0;k<views.distant;++k) {
            float3 sample;
            const float q=surfaceSample(views,views.index[k],point,direction,range*len,0,0,true,sample);
            if(q<=0) continue;
            const float w=q*q*q*q;
            const float weight=w*w;
            sum=plus(sum,sample,weight);
            total+=weight;
            best=fmaxf(best,q);
            context=plus(context,sample,q);
            support+=q;
        }
        float3 bg=fallback ? toFloat(fallback[i]) : float3{};
        if(total>1.e-9f) {
            // A single partly visible vehicle must not dominate the far
            // layer merely because its source lens was close to this eye.
            const auto near=times3(sum,1/total);
            const auto mean=times3(context,1/support);
            const float disagreement=diff(near,mean);
            const float trust=1/(1+disagreement*disagreement/(625.f+2400.f*sat(direction.z*15)));
            const auto distant=plus(times3(mean,1-trust),near,trust);
            const float weight=fallback ? sat(2.5f*best)*sat(.8f*support) : sat(4*support);
            bg=plus(times3(bg,1-weight),distant,weight);
        }
        color=plus(color,bg,t);
    }
    pixels[i]=toByte(plus(front,color,remain));
}
