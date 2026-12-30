#pragma once

// Host-resident static kd-tree leaves, GPU-resident dynamic prefix. Only changed
// slots are uploaded. A view change never changes the primitive ID of an actor.
class StaticPages {
    static constexpr unsigned page=4096;
    struct Leaf {
        float center[3],radius;
        unsigned start,length;
    };
    std::vector<Leaf> leaves;
    std::vector<Geometry> data;
    std::vector<float3> colors;
    std::vector<int> slots;
    unsigned dynamic=0,coeffs=0;

    void partition(std::vector<unsigned>& order,const std::vector<Geometry>& source,
                   unsigned start,unsigned length) {
        float lo[3]={1.e20f,1.e20f,1.e20f},hi[3]={-1.e20f,-1.e20f,-1.e20f};
        for(unsigned i=start;i<start+length;++i) {
            const auto& p=source[order[i]];
            float xyz[]={p.x,p.y,p.z};
            for(int j=0;j<3;++j) {
                if(!(std::abs(xyz[j])<1.e7f)) throw std::runtime_error("Invalid page coordinate");
                lo[j]=std::min(lo[j],xyz[j]);
                hi[j]=std::max(hi[j],xyz[j]);
            }
        }
        if(length<=page) {
            Leaf leaf{{},0,start,length};
            for(int j=0;j<3;++j) {
                leaf.center[j]=(hi[j]+lo[j])*.5f;
                leaf.radius+=(hi[j]-lo[j])*(hi[j]-lo[j])*.25f;
            }
            leaf.radius=std::sqrt(leaf.radius)+1.5f;
            leaves.push_back(leaf);
            return;
        }
        int axis=0;
        for(int j=1;j<3;++j) if(hi[j]-lo[j]>hi[axis]-lo[axis]) axis=j;
        const auto coord=[&](unsigned i) {
            const auto& p=source[i];
            return axis==0 ? p.x : axis==1 ? p.y : p.z;
        };
        const unsigned half=((length+page-1)/page/2)*page;
        auto first=order.begin()+start;
        std::nth_element(first,first+half,first+length,[&](unsigned i,unsigned j){return coord(i)<coord(j);});
        partition(order,source,start,half);
        partition(order,source,start+half,length-half);
    }
public:
    bool enabled() const {return !slots.empty();}
    unsigned init(std::ifstream& file,const std::vector<unsigned>& labels,unsigned channels,
                  unsigned budget,Buffer<unsigned>& ids,Buffer<Geometry>& geometry,Buffer<float3>& sh) {
        if(budget<page || budget>10000000 || !std::is_sorted(labels.begin(),labels.end()))
            throw std::runtime_error("Paging needs ordered IDs and a static budget of 4096..10000000");
        const unsigned n=labels.size(),stat=std::count(labels.begin(),labels.end(),0u);
        if(!stat) throw std::runtime_error("Paging needs static points");
        dynamic=n-stat; coeffs=channels;
        std::vector<unsigned> order(stat);
        for(unsigned i=0;i<stat;++i) order[i]=i;
        std::vector<Geometry> source(n);
        file.read(reinterpret_cast<char*>(source.data()),n*sizeof(Geometry));
        partition(order,source,0,stat);
        slots.resize(std::min<size_t>(budget/page,leaves.size()),-1);
        const unsigned capacity=dynamic+page*slots.size();
        geometry.reserve(capacity); sh.reserve(capacity*coeffs); ids.reserve(capacity);
        check(cudaMemset(ids.ptr,0,capacity*sizeof(unsigned)));
        if(dynamic) {
            check(cudaMemcpy(ids.ptr,labels.data()+stat,dynamic*4,cudaMemcpyHostToDevice));
            check(cudaMemcpy(geometry.ptr,source.data()+stat,dynamic*sizeof(Geometry),cudaMemcpyHostToDevice));
        }
        data.resize(stat);
        for(unsigned i=0;i<stat;++i) data[i]=source[order[i]];
        std::vector<float3> all(n*coeffs);
        file.read(reinterpret_cast<char*>(all.data()),all.size()*sizeof(float3));
        if(dynamic) check(cudaMemcpy(sh.ptr,all.data()+stat*coeffs,dynamic*coeffs*sizeof(float3),cudaMemcpyHostToDevice));
        colors.resize(stat*coeffs);
        for(unsigned i=0;i<stat;++i) std::copy_n(all.data()+order[i]*coeffs,coeffs,colors.data()+i*coeffs);
        return capacity;
    }

    unsigned select(const MeshView& view,Geometry* geometry,float3* sh,cudaStream_t stream) {
        std::vector<std::pair<float,int>> visible;
        const float sx=.5f*view.width/view.focal,sy=.5f*view.height/view.focal;
        for(unsigned i=0;i<leaves.size();++i) {
            const auto& l=leaves[i];
            auto dot=[&](int k) {
                float d=0;
                for(int j=0;j<3;++j) d+=(l.center[j]-view.eye[j])*view.axes[k+j];
                return d;
            };
            const float x=dot(0),y=dot(3),z=dot(6),r=l.radius;
            if(z+r<.4f || z-r>std::min(view.far_plane,65.f) ||
               std::abs(x)>z*sx+r*std::sqrt(1+sx*sx) ||
               std::abs(y)>z*sy+r*std::sqrt(1+sy*sy)) continue;
            visible.emplace_back(std::sqrt(x*x+y*y+z*z)-r,int(i));
        }
        std::sort(visible.begin(),visible.end());
        const unsigned n=std::min(visible.size(),slots.size());
        std::vector<bool> wanted(leaves.size());
        for(unsigned j=0;j<n;++j) wanted[visible[j].second]=true;
        std::vector<unsigned> vacant;
        for(unsigned j=0;j<n;++j) {
            const auto id=slots[j];
            if(id>=0 && wanted[id]) wanted[id]=false;
            else vacant.push_back(j);
        }
        for(unsigned j=n;j<slots.size();++j) slots[j]=-1;
        for(unsigned j=0;j<n;++j) {
            const int id=visible[j].second;
            if(!wanted[id]) continue;
            const unsigned slot=vacant.back(),start=dynamic+slot*page;
            vacant.pop_back();
            const auto& l=leaves[id];
            check(cudaMemcpyAsync(geometry+start,data.data()+l.start,l.length*sizeof(Geometry),cudaMemcpyHostToDevice,stream));
            check(cudaMemcpyAsync(sh+start*coeffs,colors.data()+l.start*coeffs,l.length*coeffs*sizeof(float3),
                                  cudaMemcpyHostToDevice,stream));
            if(l.length<page) check(cudaMemsetAsync(geometry+start+l.length,0,(page-l.length)*sizeof(Geometry),stream));
            slots[slot]=id;
        }
        if(!n && !dynamic) check(cudaMemsetAsync(geometry,0,sizeof(Geometry),stream));
        return std::max(1u,dynamic+n*page);
    }
};
