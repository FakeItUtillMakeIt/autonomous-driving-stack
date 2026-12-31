#pragma once

// A slot owns one six-camera upload in the renderer's existing grid and image buffers.
// Metadata is copied, pixel data stays on the GPU. No observations from future frames.
class TextureHistory {
    struct Key {
        uint64_t frame=0, stamp=0;
        bool valid=false;
        NativeCamera cameras[6]{};
    };
    Key keys[12]{};
    int last=-1, source=0;
    uint64_t latest=0, latestStamp=0;

    static float distance2(const float* p,const float* q) {
        float d=0;
        for(int j=0;j<3;++j) d+=(p[j]-q[j])*(p[j]-q[j]);
        return d;
    }

public:
    bool enabled=false;
    int active=0;

    int capacity(size_t cells) const {
        constexpr size_t limit=384u*1024*1024;
        return enabled ? int(std::clamp<size_t>(limit/(cells*(sizeof(GridVertex)+16*sizeof(uchar3))),1,12)) : 1;
    }

    bool invalidated(const NativeRefinement& ref,uint64_t frame,uint64_t stamp) const {
        return ref.reset || source!=ref.pose_source || frame<latest || frame-latest>2 ||
               stamp<latestStamp || stamp-latestStamp>250000000ULL;
    }

    void advance(const NativeRefinement& ref,int slots,bool resized,uint64_t frame,uint64_t stamp) {
        if(resized || invalidated(ref,frame,stamp) || frame==latest) {
            for(auto& k:keys) k.valid=false;
            last=-1;
            active=0;
        }
        source=ref.pose_source;
        latest=frame;
        latestStamp=stamp;
        if(last<0 || stamp-keys[last].stamp>3500000000ULL ||
           distance2(keys[last].cameras[0].eye,ref.views[0].eye)>.85f*.85f) {
            active=(last+1)%slots;
            last=active;
            keys[active].valid=true;
            keys[active].frame=frame;
            keys[active].stamp=stamp;
        } else {
            // A stationary frame may reuse the scratch slot but never overwrite the anchor.
            active=(last+1)%slots;
            keys[active].valid=false;
        }
    }

    void select(const MeshView& m,Views& views,uint64_t frame,uint64_t stamp,const std::vector<float>& staticZ) {
        if(keys[active].valid)
            std::copy_n(views.cameras,views.count,keys[active].cameras);
        // Choose the closest optical centre for each lens, then the best three lenses.
        struct Candidate {float score; NativeCamera camera;};
        std::vector<Candidate> ranked;
        for(int k=0;k<views.count;++k) {
            float best=1.e6f;
            NativeCamera chosen{};
            for(const auto& item:keys) {
                if(!item.valid || item.frame>=frame || item.stamp>=stamp ||
                   stamp-item.stamp>3500000000ULL) continue;
                auto c=item.cameras[k];
                if(!staticZ.empty()) c.eye[2]+=staticZ[frame]-staticZ[item.frame];
                const auto* a=c.rays+6;
                float aim=0;
                for(int j=0;j<3;++j) aim+=a[j]*m.axes[6+j];
                const float d=distance2(m.eye,c.eye);
                const float score=d+12.f*(1-aim);
                if(aim>.12f && d<36 && score<best) {
                    chosen=c;
                    best=score;
                }
            }
            if(best<1.e6f) ranked.push_back({best,chosen});
        }
        std::sort(ranked.begin(),ranked.end(),[](const auto& a,const auto& b){return a.score<b.score;});
        for(size_t i=0;i<std::min<size_t>(3,ranked.size());++i)
            views.past[views.history++]=ranked[i].camera;
    }
};
