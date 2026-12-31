#pragma once

// Included by the native renderer inside its private CUDA namespace.
struct Views {
    int count,width,height,quality;
    float ground,staticDelta;
    NativeCamera cameras[6];
    int history;
    NativeCamera past[3];
    const uchar4* env;
    unsigned envWidth,envHeight;
    float mix;
};

__device__ float sat(float x) { return fminf(1.f,fmaxf(x,0.f)); }
__device__ float3 plus(float3 a,float3 b,float w) { return {a.x+w*b.x,a.y+w*b.y,a.z+w*b.z}; }
__device__ float3 times3(float3 a,float w) { return {a.x*w,a.y*w,a.z*w}; }
__device__ float3 toFloat(uchar3 c) { return {float(c.x),float(c.y),float(c.z)}; }
__device__ uchar3 toByte(float3 c) {
    return make_uchar3(sat(c.x/255)*255+.5f,sat(c.y/255)*255+.5f,sat(c.z/255)*255+.5f);
}
__device__ float diff(float3 a,float3 b) {
    return (fabsf(a.x-b.x)+2*fabsf(a.y-b.y)+fabsf(a.z-b.z))*.25f;
}

__device__ float3 sampleCamera(const NativeCamera& c,float u,float v,int width) {
    const auto* p=reinterpret_cast<const uchar3*>(c.bgr)+int(v)*width+int(u);
    const float x=u-int(u),y=v-int(v);
    float3 sum{};
    sum=plus(sum,toFloat(p[0]),(1-x)*(1-y));
    sum=plus(sum,toFloat(p[1]),x*(1-y));
    sum=plus(sum,toFloat(p[width]),(1-x)*y);
    sum=plus(sum,toFloat(p[width+1]),x*y);
    return {sum.x*c.gain*c.color_gain[0],sum.y*c.gain*c.color_gain[1],sum.z*c.gain*c.color_gain[2]};
}

__device__ bool projectCamera(const NativeCamera& c,float3 v,int w,int h,float& u,float& y,float& z) {
    const float* r=c.rays;
    z=r[6]*v.x+r[7]*v.y+r[8]*v.z;
    if (!(z>.05f)) return false;
    u=(r[0]*v.x+r[1]*v.y+r[2]*v.z)/z;
    y=(r[3]*v.x+r[4]*v.y+r[5]*v.z)/z;
    return u>=0 && y>=0 && u<4*w-1 && y<4*h-1;
}

// Reproject a point from its displayed object pose back to the selected
// sensor snapshot. Static points are already in the world frame.
__device__ float3 observationPoint(float3 p,const Pose& current,const Pose& displayed) {
    const auto local=rotated(displayed,{p.x-displayed.x,p.y-displayed.y,p.z-displayed.z},-1.f);
    const auto delta=rotated(current,local);
    return {current.x+delta.x,current.y+delta.y,current.z+delta.z};
}

// Inverse depth is affine on a plane. Estimate its centre from symmetric
// static pairs, so an oblique wall keeps its slope. Never change the Z buffer.
__device__ float facadeDepth(MeshView m,int i,const float* depth,const unsigned* owners) {
    const float z=depth[i];
    if(i%m.width<4 || i%m.width>=m.width-4 || i<4*m.width || i>=(m.height-4)*m.width) return z;
    const int offsets[]={4,4*m.width,3*m.width+3,3*m.width-3};
    float sum=1/z,weight=1;
    for(int k=0;k<4;++k) {
        const int l=i-offsets[k],r=i+offsets[k];
        const float a=depth[l],b=depth[r];
        if(owners[l] || owners[r] || !(fabsf(a-z)<.04f*z && fabsf(b-z)<.04f*z)) continue;
        const float inv=.5f*(1/a+1/b);
        const float w=sat(1-fabsf(z*inv-1)/.018f);
        sum+=w*inv;
        weight+=w;
    }
    return weight>=2.5f ? weight/sum : z;
}

// Sample local contrast from the source photograph only inside a coherent
// structure patch. Keep the low-frequency illumination close to the RVGS.
__device__ float3 facadeColor(const NativeCamera& c,float u,float v,int w,int h,float3 rgb) {
    const int x=int(u*.25f),y=int(v*.25f);
    if(x<1 || x>=w-1 || y<1 || y>=h-1) return rgb;
    const auto* center=c.grid+y*w+x;
    const int offsets[]={-1,1,-w,w};
    for(int k=0;k<4;++k) {
        const auto p=center[offsets[k]];
        if(p.pad!=7 || fabsf(p.camera_z-center->camera_z)>.09f+.025f*center->camera_z) return rgb;
    }
    float3 mean{};
    mean=plus(mean,sampleCamera(c,u-3,v,4*w),.25f);
    mean=plus(mean,sampleCamera(c,u+3,v,4*w),.25f);
    mean=plus(mean,sampleCamera(c,u,v-3,4*w),.25f);
    mean=plus(mean,sampleCamera(c,u,v+3,4*w),.25f);
    const auto high=plus(rgb,mean,-1);
    const float gain=fminf(.85f,16.f/fmaxf(1,fmaxf(fabsf(high.x),fmaxf(fabsf(high.y),fabsf(high.z)))));
    return plus(rgb,high,gain);
}

// Historical exposures can see surfaces outside the current camera footprint.
// Require a continuous depth neighborhood and a compatible static appearance.
__device__ float3 historyColor(const Views& views,float3 point,float3 ray,float3 color) {
    const int w=views.width,h=views.height;
    float3 sum{};
    float best=0,total=0;
    for(int k=0;k<views.history;++k) {
        const auto& c=views.past[k];
        const float3 q={point.x-c.eye[0],point.y-c.eye[1],point.z-c.eye[2]};
        float u,v,d;
        if(!projectCamera(c,q,w,h,u,v,d) || d<2 || d>48) continue;
        const float border=fminf(fminf(u,4*w-1-u),fminf(v,4*h-1-v));
        if(border<6) continue;
        const auto* cell=c.grid+int(v*.25f)*w+int(u*.25f);
        const float tolerance=.18f+.058f*d;
        float conf=sat(1.7f*(1-fabsf(cell->camera_z-d)/tolerance));
        if(conf<=0 || cell->pad==1 || cell->pad==3 || cell->pad==8 || cell->pad==9) continue;
        const int offsets[]={-1,1,-w,w};
        for(int j=0;j<4;++j) {
            const auto& p=cell[offsets[j]];
            if(p.pad==3 || p.pad==8 || p.pad==9 || !(fabsf(p.camera_z-d)<tolerance)) conf=0;
        }
        if(conf<=0) continue;
        const float cosine=(q.x*ray.x+q.y*ray.y+q.z*ray.z)*
            rsqrtf((q.x*q.x+q.y*q.y+q.z*q.z)*(ray.x*ray.x+ray.y*ray.y+ray.z*ray.z));
        const auto tex=sampleCamera(c,u,v,4*w);
        conf*=sat((cosine-.88f)*10)*sat(border/50)*sat((85.f-diff(tex,color))/54.f);
        if(conf<.08f) continue;
        // Reuse the local contrast, not an entire patch of older illumination.
        float3 mean{};
        mean=plus(mean,sampleCamera(c,u-3,v,4*w),.25f);
        mean=plus(mean,sampleCamera(c,u+3,v,4*w),.25f);
        mean=plus(mean,sampleCamera(c,u,v-3,4*w),.25f);
        mean=plus(mean,sampleCamera(c,u,v+3,4*w),.25f);
        const float detail=diff(tex,mean);
        const float scale=fminf(1.f,15.f/fmaxf(1.f,detail));
        const float3 high=plus(tex,mean,-1);
        const float3 adjusted=plus(color,plus(tex,color,-1),.20f*sat(detail/8));
        best=fmaxf(best,conf);
        total+=conf*conf;
        sum=plus(sum,plus(adjusted,high,.85f*scale),conf*conf);
    }
    if(total<=0) return color;
    return plus(times3(color,1-.67f*best),sum,.67f*best/total);
}

__global__ void texturePass(MeshView m,Views views,const float* depth,const unsigned char* transmission,
                            const unsigned* owners,const Pose* poses,const Pose* adjacent,float fraction,
                            uchar3* pixels,uchar3* fallbackBuffer) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=m.width*m.height) return;
    const float x=(i%m.width+.5f-m.width*.5f)/m.focal;
    const float y=(m.height*.5f-i/m.width-.5f)/m.focal;
    const auto a=m.axes;
    const float3 ray={a[6]+a[0]*x+a[3]*y,a[7]+a[1]*x+a[4]*y,a[8]+a[2]*x+a[5]*y};
    const float3 eye={m.eye[0],m.eye[1],m.eye[2]};
    const int w=views.width,h=views.height;
    const float z=depth[i],t=transmission[i]*(1.f/255);
    const unsigned id=owners[i];
    float3 color=toFloat(pixels[i]);
    // Mixed silhouettes, low coverage and near-road surfaces retain their
    // original colour. SurfaceVertex kinds 1,3,8,9 are ground, edge, traffic, sky.
    if (id!=~0u && (id==0 || views.quality>=75) && t<.12f && z>1 && z<46) {
        float3 point=plus(eye,ray,z);
        if(!id) point.z-=views.staticDelta;
        if (id && adjacent) point=observationPoint(point,poses[id],blendPose(poses[id],adjacent[id],fraction));
        float3 sum{};
        float total=0,best=0;
        for(int k=0;k<views.count;++k) {
            const auto& c=views.cameras[k];
            const float3 q={point.x-c.eye[0],point.y-c.eye[1],point.z-c.eye[2]};
            float u,v,d;
            if (!projectCamera(c,q,w,h,u,v,d) || d<1) continue;
            auto cell=c.grid[int(v*.25f)*w+int(u*.25f)];
            const bool facade=views.quality>=79 && !id && cell.pad==7;
            if (facade) {
                const float corrected=facadeDepth(m,i,depth,owners);
                if (!projectCamera(c,plus(q,ray,corrected-z),w,h,u,v,d)) continue;
                cell=c.grid[int(v*.25f)*w+int(u*.25f)];
                if (cell.pad!=7) continue;
            }
            if (cell.pad==1 || cell.pad==3 || cell.pad==9 || (id && cell.pad!=8) ||
                (fallbackBuffer && !id && cell.pad==8)) continue;
            const float agreement=1-fabsf(d-cell.camera_z)/(.12f+.035f*d);
            if (!(agreement>0)) continue;
            const float cosAngle=(ray.x*q.x+ray.y*q.y+ray.z*q.z)*
                rsqrtf((1+x*x+y*y)*(q.x*q.x+q.y*q.y+q.z*q.z));
            const float edge=fminf(fminf(u,4*w-1-u),fminf(v,4*h-1-v));
            const float confidence=sat(agreement*1.5f)*sat((cosAngle-.47f)*2.5f)*sat(edge/60);
            if (confidence<.05f) continue;
            auto sample=sampleCamera(c,u,v,4*w);
            const float support=confidence*sat((78-diff(color,sample))/50);
            if (facade && support>0) sample=facadeColor(c,u,v,w,h,sample);
            sum=plus(sum,sample,support*support);
            total+=support*support;
            best=fmaxf(best,support);
        }
        if(total>0) {
            const float weight=(id ? .38f : .46f)*best;
            color=plus(times3(color,1-weight),sum,weight/total);
        }
    }
    if(views.history && !id && t<.08f && z>2 && z<48) {
        const float d=facadeDepth(m,i,depth,owners);
        auto point=plus(eye,ray,d);
        point.z-=views.staticDelta;
        color=historyColor(views,point,ray,color);
    }
    // Sky is translation invariant. For distant scenery, intersect a ground
    // plane or use a finite shell. Feather only compatible camera observations.
    if(views.quality>=76 && t>=.015f && ray.z>-.16f) {
        // Approach the horizon continuously, so sky classification errors
        // cannot displace roof edges by the full camera baseline.
        const float inv=fminf(1.f/24,fmaxf(0.f,-ray.z/views.ground));
        float3 sky{},far{},fallback{};
        float sw=0,fw=0,best=0;
        for(int k=0;k<views.count;++k) {
            const auto& c=views.cameras[k];
            float u,v,d;
            if(projectCamera(c,ray,w,h,u,v,d)) {
                const auto kind=c.grid[int(v*.25f)*w+int(u*.25f)].pad;
                if(kind==9) {
                    const float weight=d*d*sat(fminf(u,4*w-1-u)/100+.01f);
                    sky=plus(sky,sampleCamera(c,u,v,4*w),weight);
                    sw+=weight;
                    continue;
                }
            }
            const float3 offset={eye.x-c.eye[0],eye.y-c.eye[1],eye.z-c.eye[2]};
            if (!projectCamera(c,plus(ray,offset,inv),w,h,u,v,d)) continue;
            const auto cell=c.grid[int(v*.25f)*w+int(u*.25f)];
            const auto sample=sampleCamera(c,u,v,4*w);
            if(d>best) {
                best=d;
                fallback=sample;
                // The rig can see a close vehicle where the chase view sees
                // distant road. Prefer a clear ray just above the silhouette.
                if ((!fallbackBuffer || !views.env) && (cell.pad==8 || (cell.camera_z>0 && cell.camera_z<12))) {
                    for(int step=1;step<=12;++step) {
                        const float y0=v-step*(h*.04f);
                        if(y0<0) break;
                        const auto above=c.grid[int(y0*.25f)*w+int(u*.25f)];
                        if(above.camera_z>18 && above.pad!=8 && above.pad!=3) {
                            fallback=sampleCamera(c,u,y0,4*w);
                            break;
                        }
                    }
                }
            }
            if(cell.pad==9 || cell.pad==8 || (cell.camera_z>0 && cell.camera_z<12)) continue;
            const float edge=fminf(fminf(u,4*w-1-u),fminf(v,4*h-1-v));
            const float weight=d*d*sat(edge/100+.01f);
            far=plus(far,sample,weight);
            fw+=weight;
        }
        auto bg=sw>0 ? times3(sky,1/sw) : fw>0 ? times3(far,1/fw) : fallback;
        if(views.env && fallbackBuffer) {
            // Unobserved rays in the static atlas fall back to the learned
            // environment. Filter premultiplied samples across the azimuth seam.
            const int w=views.envWidth,h=views.envHeight;
            const float u=(atan2f(ray.y,ray.x)*.159154943f+.5f)*w-.5f;
            const float v=(atan2f(ray.z,hypotf(ray.x,ray.y))+.16f)*h-.5f;
            const int x=int(floorf(u)),y=int(floorf(v));
            const float dx=u-x,dy=v-y;
            float3 sum{};
            float mass=0;
            for(int j=0;j<4;++j) {
                const int a=(w+x+(j&1))%w,b=y+(j>>1);
                if(b<0 || b>=h) continue;
                const auto p=views.env[b*w+a],q=views.env[(b+h)*w+a];
                const float c=(j&1 ? dx : 1-dx)*(j&2 ? dy : 1-dy)/255;
                const float r=c*(1-views.mix)*p.w,s=c*views.mix*q.w;
                mass+=r+s;
                sum=plus(sum,{float(p.x),float(p.y),float(p.z)},r);
                sum=plus(sum,{float(q.x),float(q.y),float(q.z)},s);
            }
            const float weight=sw>0 ? .35f : fw>0 ? .50f : 1.f/fmaxf(.24f,mass);
            bg=plus(times3(bg,1-weight*mass),sum,weight);
        } else if(views.env) {
            const int w=views.envWidth,h=views.envHeight;
            const int u=int((atan2f(ray.y,ray.x)*.159154943f+.5f)*w)%w;
            const int v=int((atan2f(ray.z,hypotf(ray.x,ray.y))+.16f)*h);
            if(v>=0 && v<h && u>=0) {
                const uchar4 p=views.env[v*w+u],q=views.env[(v+h)*w+u];
                const float a=(1-views.mix)*p.w/255.f,b=views.mix*q.w/255.f;
                // Prefer live rays for well-supported occlusion boundaries.
                const float weight=sw>0 ? .36f : fw>0 ? .22f : .95f;
                const float3 learned={a*p.x+b*q.x,a*p.y+b*q.y,a*p.z+b*q.z};
                bg=plus(times3(bg,1-weight*(a+b)),learned,weight);
            }
        }
        if(fallbackBuffer) fallbackBuffer[i]=toByte(bg);
        else color=plus(color,bg,t);
    }
    pixels[i]=toByte(color);
}

// Reproject the last display sample into the static scene, before sharpening,
// vehicle compositing and UI. Invalid depths also mask moving or mixed pixels.
struct History {
    MeshView view;
    const uchar3* colors;
    const float* depth;
    float weight;
};

__global__ void stabilize(MeshView m,History old,const uchar3* src,const float* depth,
                          const unsigned* owners,uchar3* dst,float* staticDepth,const unsigned* moving,
                          const unsigned char* transmittance) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=m.width*m.height) return;
    // Rigid panels were already reprojected in their own local frames.
    if(!moving || !moving[i]) dst[i]=src[i];
    // Mark a clear distant ray only in the private history buffer. Its
    // direction rotates with the camera, without any translational parallax.
    const bool distant=transmittance && transmittance[i]>230 && depth[i]>1.e20f;
    const float z=distant ? 1.f : depth[i];
    const bool valid=!owners[i] && (distant || (z>1 && z<64));
    staticDepth[i]=valid ? (distant ? -1.f : z) : 0;
    if(!valid || !old.colors) return;

    const float x=(i%m.width+.5f-m.width*.5f)/m.focal;
    const float y=(m.height*.5f-i/m.width-.5f)/m.focal;
    const auto a=m.axes;
    const auto& p=old.view;
    const auto b=p.axes;
    const float dx=(distant ? 0.f : m.eye[0]-p.eye[0])+z*(a[6]+a[0]*x+a[3]*y);
    const float dy=(distant ? 0.f : m.eye[1]-p.eye[1])+z*(a[7]+a[1]*x+a[4]*y);
    const float dz=(distant ? 0.f : m.eye[2]-p.eye[2])+z*(a[8]+a[2]*x+a[5]*y);
    const float d=dx*b[6]+dy*b[7]+dz*b[8];
    if(!(d>(distant ? .1f : 1.f))) return;
    const float u=(p.width-1)*.5f+p.focal*(dx*b[0]+dy*b[1]+dz*b[2])/d;
    const float v=(p.height-1)*.5f-p.focal*(dx*b[3]+dy*b[4]+dz*b[5])/d;
    if(!(u>=0 && v>=0 && u<p.width-1 && v<p.height-1)) return;

    // Reject each bilinear tap separately so foreground colour cannot bleed
    // over a newly revealed background. Use only well-supported footprints.
    const int j=int(v)*p.width+int(u);
    float3 sum{};
    float total=0;
    for(int k=0;k<4;++k) {
        const int idx=j+(k&1)+(k>>1)*p.width;
        const float dz=fabsf(old.depth[idx]-d);
        const float w=(k&1 ? u-int(u) : 1-(u-int(u)))*(k&2 ? v-int(v) : 1-(v-int(v)));
        const float support=distant ? (old.depth[idx]<0 ? w : 0.f) : w*sat(1.5f-dz/(.075f+.022f*d));
        sum=plus(sum,toFloat(old.colors[idx]),support);
        total+=support;
    }
    if(total<.5f) return;
    const auto past=times3(sum,1/total);
    const auto now=toFloat(src[i]);
    const float error=diff(now,past);
    const float alpha=old.weight*total*(distant ? sat((32-error)/21) :
                                      sat((60-error)/32)*fminf(1.f,15/fmaxf(error,1.f)));
    dst[i]=toByte(plus(times3(now,1-alpha),past,alpha));
}

// Apply only the low-frequency component of the temporal correction.
// The high-frequency component comes from the current camera and Gaussian
// observations. Keep this pass out of the feedback loop.
__global__ void recoverDetail(int width,int height,const uchar3* stable,const float* depth,const uchar3* colors,
                              uchar3* dst,const unsigned* moving,bool calibrated) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=width*height) return;
    dst[i]=colors[i];
    if(moving && moving[i]) {
        // Keep this frame's edges on rims and lights. Apply only the
        // coherent colour correction across the same visible body panel.
        const int x=i%width,y=i/width;
        const unsigned ref=moving[i];
        float3 delta{};
        float total=0;
        for(int v=-2;v<=2;++v) for(int u=-2;u<=2;++u) {
            if(x+u<0 || x+u>=width || y+v<0 || y+v>=height) continue;
            const int j=i+u+v*width;
            const unsigned hit=moving[j];
            if((hit>>16)!=(ref>>16)) continue;
            const float dz=abs(int(hit&65535)-int(ref&65535));
            const float w=sat(1.5f-.004f*dz);
            delta=plus(delta,plus(toFloat(stable[j]),toFloat(colors[j]),-1),w);
            total+=w;
        }
        dst[i]=toByte(plus(toFloat(colors[i]),delta,1/total));
        return;
    }
    if(depth[i]==0) return;
    const int x=i%width,y=i/width;
    const auto now=toFloat(colors[i]);
    float3 delta{};
    float total=0;
    for(int v=-3;v<=3;++v) for(int u=-3;u<=3;++u) {
        if(x+u<0 || x+u>=width || y+v<0 || y+v>=height) continue;
        const int j=i+u+v*width;
        const float w=depth[i]<0 ? float(depth[j]<0) :
                      sat(1.5f-fabsf(depth[j]-depth[i])/(.08f+.025f*depth[i]));
        delta=plus(delta,plus(toFloat(stable[j]),toFloat(colors[j]),-1),w);
        total+=w;
    }
    const auto corrected=plus(now,delta,1/total);
    // Restore current detail at edges. In flat areas keep more of the
    // aligned result to suppress per-frame color fluctuations.
    const auto history=toFloat(stable[i]);
    const float blend=calibrated ? (depth[i]<0 ? .20f : .06f)*sat(1.f-diff(corrected,history)/16.f) : 0.f;
    dst[i]=toByte(plus(times3(corrected,1-blend),history,blend));
}

// Bounded, depth-aware detail recovery before the ego and UI passes.
__global__ void detailPass(int w,int h,const uchar3* src,const float* depth,uchar3* dst) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=w*h) return;
    dst[i]=src[i];
    if (i<w || i>=w*(h-1) || i%w==0 || i%w==w-1 || !(depth[i]<60)) return;
    const auto center=toFloat(src[i]);
    float3 sum{};
    float weight=0;
    for (int y=-1;y<=1;++y) for(int x=-1;x<=1;++x) {
        const int k=i+y*w+x;
        if(k==i || fabsf(depth[k]-depth[i])>.08f+.035f*depth[i]) continue;
        const auto c=toFloat(src[k]);
        const float a=sat(1-diff(center,c)/65);
        sum=plus(sum,c,a);
        weight+=a;
    }
    if(weight>=3) {
        const auto high=plus(center,sum,-1/weight);
        const float gain=fminf(.62f,10.f/fmaxf(1.f,fmaxf(fabsf(high.x),fmaxf(fabsf(high.y),fabsf(high.z)))));
        dst[i]=toByte(plus(center,high,gain));
    }
}
