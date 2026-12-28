#pragma once

#include "camera_surface.h"
#include "splat.h"
#include "vehicle_surface.h"
#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace lidar_core::nodes::view {

// Keep measured colours separate from the depth network's supplemental points.
// Local metric coordinates follow a track, never a persistent map tile.
class VehicleTextureMemory {
    struct Cell {
        cv::Vec3f local;
        cv::Vec3b bgr;
        uint64_t frame;
        int support=1;
        bool inferred=false;
        unsigned char free_space_votes=0;
        bool hidden=false;
    };
    struct Track {
        std::unordered_map<int,Cell> samples;
        cv::Vec3f center, size;
        float yaw = 0;
        int category=0;
        cv::Vec3f velocity{};
        uint64_t last_frame=0, last_ns=0;
        bool moving_estimate=false;
    };
    // A sparse angular range test in the current LiDAR frame. Only raw
    // returns vote on occupancy. No evidence means "unknown", not free.
    struct Visibility {
        std::vector<float> nearest;
        static int bin(const cv::Vec3f& p,float r) {
            int x=cvRound(2*cv::fastAtan2(p[1],p[0]))%720;
            int y=cvRound(128*p[2]/r)+96;
            return unsigned(y)<192 ? y*720+x : -1;
        }
        void build(const std::vector<Splat>& raw) {
            if (raw.empty()) return;
            nearest.assign(720*192,0.f);
            for (auto& s:raw) {
                cv::Vec3f p(s.x,s.y,s.z);
                const float r=std::sqrt(p.dot(p));
                if (!(r>1 && r<90)) continue;
                const int i=bin(p,r);
                if (i>=0 && (!nearest[i] || r<nearest[i])) nearest[i]=r;
            }
        }
        // Return +1 if foreground hides p, -1 if the beam traverses p.
        int conflict(const cv::Vec3f& p) const {
            if (nearest.empty()) return 0;
            float r=std::sqrt(p.dot(p));
            if (!(r>1 && r<90)) return 0;
            const int i=bin(p,r);
            if (i<0 || !nearest[i]) return 0;
            const float tolerance=.18f+.012f*r;
            return r>nearest[i]+tolerance ? 1 : r<nearest[i]-tolerance ? -1 : 0;
        }
    };

    // Reject ambiguous samples rather than allowing two local models to
    // acquire identical measurements. Test only intersecting XY bounds.
    struct Neighbor {
        const core::Detection* box;
        float c,s;
        bool contains(const Splat& p) const {
            const float x=p.x-box->x, y=p.y-box->y;
            return std::abs(p.z-box->z)<=.5f*box->h &&
                std::abs(c*x+s*y)<=.5f*box->w && std::abs(c*y-s*x)<=.5f*box->l;
        }
    };
    std::unordered_map<int,Track> tracks_;
    core::EgoPosePacket previous_;

public:
    size_t update(CameraSurfaces& surfaces, const core::EgoPosePacket& pose,
                  const std::vector<Splat>& measured, int frames) {
        if (!pose.valid || pose.degraded || pose.reset_map || !previous_.valid ||
            previous_.source != pose.source || pose.frame_id != previous_.frame_id+1 ||
            pose.timestamp_ns <= previous_.timestamp_ns ||
            pose.timestamp_ns - previous_.timestamp_ns > 750000000)
            tracks_.clear();
        previous_ = pose;
        if (!pose.valid || pose.degraded || frames <= 0) return 0;
        std::unordered_map<int,Track> next;
        size_t reused = 0;
        const bool objects=surfaces.version>=25;
        const bool dynamic=surfaces.version>=34;
        Visibility visibility;
        if (dynamic && !surfaces.occluders.empty()) visibility.build(measured);
        std::vector<Splat> image_samples;
        if (objects && !surfaces.occluders.empty()) {
            const auto& t=pose.transform;
            const cv::Matx33f inv(t[0],t[4],t[8],t[1],t[5],t[9],t[2],t[6],t[10]);
            for (const auto& grid:surfaces.grids) for (size_t i=0;i<grid.size();i+=2) {
                const auto& v=grid[i];
                if (v.kind!=SurfaceVertex::Traffic || !(v.camera_z>2 && v.camera_z<35)) continue;
                auto p=inv*(v.world-cv::Vec3f(t[3],t[7],t[11]));
                image_samples.push_back({p[0],p[1],p[2],.05f,v.bgr[2],v.bgr[1],v.bgr[0]});
            }
        }
        for (auto& object : surfaces.occluders) {
            const auto& b = object.box;
            if ((b.class_id!=0 && !(objects && (b.class_id==1 || b.class_id==2))) || b.w > 16 || b.l > 16 || b.h > 8 ||
                next.count(b.track_id)) continue;
            std::vector<Neighbor> overlap;
            if (dynamic) for (const auto& other:surfaces.occluders) {
                const auto& a=other.box;
                if (&a==&b || a.track_id==b.track_id) continue;
                const float radius=.5f*(a.w+a.l+b.w+b.l);
                if (std::abs(a.x-b.x)<radius && std::abs(a.y-b.y)<radius &&
                    std::abs(a.z-b.z)<.5f*(a.h+b.h))
                    overlap.push_back({&a,std::cos(a.rt),std::sin(a.rt)});
            }
            const auto center = .5f*(object.corners[0]+object.corners[7]);
            const cv::Vec3f size(b.w,b.l,b.h);
            float yaw = b.rt + core::yawFromTransform(pose.transform);
            float c = std::cos(b.rt), s = std::sin(b.rt);
            auto& track = next[b.track_id];
            const auto it = tracks_.find(b.track_id);
            if (it != tracks_.end()) {
                const auto& old = it->second;
                const float cosine = std::cos(yaw-old.yaw);
                bool match = old.category==b.class_id && std::abs(cosine) > .7f && cv::norm(center-old.center) < 6;
                for (int k=0; k<3; ++k)
                    match &= std::max(size[k],old.size[k]) <= 1.5f*std::min(size[k],old.size[k]);
                if (match && dynamic) {
                    // World coordinates remove ego motion. A constant velocity
                    // prediction gates identity changes, never drives rendering.
                    const float dt=float(pose.timestamp_ns-old.last_ns)*1.e-9f;
                    const float speed=b.class_id==0 ? 48.f : b.class_id==1 ? 7.f : 18.f;
                    const float drift=b.class_id==0 ? .70f : .38f;
                    const auto delta=center-old.center;
                    match=dt>0 && dt<=.4f && cv::norm(delta)<drift+dt*speed &&
                          (!old.moving_estimate ||
                           cv::norm(delta-old.velocity*dt)<drift+dt*dt*15.f);
                    if (match) {
                        const auto measured_velocity=delta*(1.f/dt);
                        track.velocity=old.moving_estimate ?
                            .55f*old.velocity+.45f*measured_velocity : measured_velocity;
                        track.moving_estimate=true;
                    }
                }
                if (match) {
                    if (cosine < 0) {
                        c = -c;
                        s = -s;
                        yaw += float(CV_PI);
                    }
                    track.samples = std::move(it->second.samples);
                }
            }
            track.last_frame=pose.frame_id;
            track.last_ns=pose.timestamp_ns;
            track.category=b.class_id;
            track.yaw = yaw;
            track.size = size;
            track.center = center;
            auto& cells = track.samples;
            const auto inside = [&](const cv::Vec3f& q) {
                return std::abs(q[0]) <= b.w*.5f && std::abs(q[1]) <= b.l*.5f &&
                       q[2] > -.35f*b.h && q[2] <= .5f*b.h;
            };
            auto voxel=[](const cv::Vec3f& q) {
                int key=0;
                for (float value:q.val) key=key*256+int((value+8)*12.5f);
                return key;
            };
            const bool rigid=surfaces.version>=55 && b.class_id==0;
            if (rigid && cells.size()>=5 && frames>1 && measured.size()>=5) {
                BodyRegistration registration(size);
                for (const auto& item:cells) {
                    const auto& cell=item.second;
                    if (!cell.inferred && !cell.hidden && cell.frame+1==pose.frame_id)
                        registration.reference(cell.local,cell.bgr);
                }
                for (const auto& p:measured) {
                    const float dx=p.x-b.x,dy=p.y-b.y;
                    const cv::Vec3f q(c*dx+s*dy,c*dy-s*dx,p.z-b.z);
                    if (!inside(q) || std::any_of(overlap.begin(),overlap.end(),
                        [&](const Neighbor& neighbor){return neighbor.contains(p);})) continue;
                    registration.observe(q,{p.b,p.g,p.r});
                }
                const auto shift=registration.solve();
                if (shift.dot(shift)>0) {
                    // Re-key only old samples. Current observations remain in
                    // their original metric positions. Check visibility below.
                    std::unordered_map<int,Cell> aligned;
                    aligned.reserve(cells.size());
                    for (auto& item:cells) {
                        auto& cell=item.second;
                        cell.local+=shift;
                        if (!inside(cell.local)) continue;
                        auto entry=aligned.emplace(voxel(cell.local),cell);
                        auto& chosen=entry.first->second;
                        if (chosen.frame<cell.frame ||
                            (chosen.frame==cell.frame && chosen.inferred && !cell.inferred)) chosen=cell;
                    }
                    cells.swap(aligned);
                }
            }
            auto lifetime=[&](const Cell& cell) {
                if (!dynamic) return frames;
                // Shorter persistence on articulated bodies and monocular
                // depth than on rigid, directly observed car surfaces.
                const int limit=b.class_id==0 ? frames : (b.class_id==1 ? 2 : 3);
                return std::min(frames,cell.inferred ? std::min(2,limit) : limit);
            };
            for (auto pos=cells.begin(); pos!=cells.end();) {
                auto& cell=pos->second;
                if (pose.frame_id-cell.frame >= uint64_t(lifetime(cell))) {
                    pos=cells.erase(pos);
                    continue;
                }
                if (dynamic) {
                    // Test reprojected tracks against *current* raw returns.
                    // Foreground hides a sample. Two free-space votes retire it.
                    const auto& q=cell.local;
                    const Splat current{b.x+c*q[0]-s*q[1],b.y+s*q[0]+c*q[1],b.z+q[2],0,0,0,0};
                    const int conflict=visibility.conflict({current.x,current.y,current.z});
                    cell.free_space_votes=conflict<0 ? cell.free_space_votes+1 : 0;
                    if (cell.free_space_votes>=2) {
                        pos=cells.erase(pos);
                        continue;
                    }
                    cell.hidden=conflict || std::any_of(overlap.begin(),overlap.end(),
                        [&](const Neighbor& neighbor){return neighbor.contains(current);});
                }
                ++pos;
            }
            // LiDAR has priority within a cell. Add semantic RGB-D samples near
            // the visible shell, avoiding the interior and the ground.
            for (size_t i=0;i<measured.size()+image_samples.size();++i) {
                const bool inferred=i>=measured.size();
                const auto& p=inferred?image_samples[i-measured.size()]:measured[i];
                const float dx=p.x-b.x, dy=p.y-b.y;
                const cv::Vec3f q(c*dx+s*dy, c*dy-s*dx, p.z-b.z);
                if (!inside(q)) continue;
                if (inferred && std::max({std::abs(q[0])/b.w,std::abs(q[1])/b.l,q[2]/b.h})<.29f)
                    continue;
                if (dynamic) {
                    if (std::any_of(overlap.begin(),overlap.end(),
                        [&](const Neighbor& neighbor){return neighbor.contains(p);})) continue;
                    if (inferred && visibility.conflict({p.x,p.y,p.z})) continue;
                }
                // At most 16 m per axis, at 8 cm resolution.
                const int key=voxel(q);
                auto pos = cells.find(key);
                if (pos == cells.end()) {
                    if (cells.size() < (objects?4096u:1024u))
                        cells.emplace(key,Cell{q,{p.b,p.g,p.r},pose.frame_id,inferred?0:1,inferred});
                    continue;
                }
                auto& cell = pos->second;
                if (cell.frame == pose.frame_id) continue;
                if (dynamic && inferred && !cell.inferred && pose.frame_id-cell.frame<3)
                    continue;
                cv::Vec3b color(p.b,p.g,p.r);
                const bool consistent=cv::norm(color,cell.bgr,cv::NORM_INF)<48;
                if (consistent)
                    for (int k=0; k<3; ++k) color[k] = (2*color[k]+cell.bgr[k]+1)/3;
                const int support=consistent?std::min(6,cell.support+1):int(!inferred);
                const bool smooth=objects && consistent && (!rigid || inferred);
                cell = {smooth ? .7f*q+.3f*cell.local : q,color,pose.frame_id,support,inferred};
            }
            const bool fit_body=surfaces.version>=43 && b.class_id==0 && cells.size()>=5;
            VehicleSurface body;
            if (fit_body) {
                body.reset(size,cells.size());
                for (const auto& entry:cells) {
                    const auto& cell=entry.second;
                    if (cell.hidden || !inside(cell.local)) continue;
                    const float fresh=1.f-float(pose.frame_id-cell.frame)/lifetime(cell);
                    body.observe(cell.local,cell.bgr,fresh,!cell.inferred);
                }
            }
            auto& samples = object.texture;
            samples.reserve(cells.size());
            if (objects) object.model.reserve(cells.size());
            for (const auto& entry : cells) {
                const auto& cell = entry.second;
                auto q = cell.local;
                if (cell.hidden || !inside(q)) continue;
                VehicleSurface::Patch patch;
                const bool fitted=fit_body && body.fit(q,cell.bgr,patch);
                // Adjust only inferred samples. Keep the measured coordinates
                // and the persistent track memory independent of the fit.
                if (fitted && cell.inferred) {
                    const auto target=q+patch.normal*patch.offset;
                    const Splat hit{b.x+c*target[0]-s*target[1],b.y+s*target[0]+c*target[1],
                                    b.z+target[2],0,0,0,0};
                    if (inside(target) && !visibility.conflict({hit.x,hit.y,hit.z}) &&
                        std::none_of(overlap.begin(),overlap.end(),
                            [&](const Neighbor& neighbor){ return neighbor.contains(hit); }))
                        q=target;
                }
                cv::Vec3f world;
                core::transformPoint(pose.transform,b.x+c*q[0]-s*q[1],b.y+s*q[0]+c*q[1],b.z+q[2],
                                     world[0],world[1],world[2]);
                const auto age = pose.frame_id-cell.frame;
                float fade=1.f-float(age)/lifetime(cell);
                if (dynamic && cell.inferred) fade*=.70f;
                if (rigid && age) {
                    // Downweight unsupported leftovers after the vehicle moves.
                    if (cell.inferred || cell.support<2) fade*=.7f;
                    else fade=std::sqrt(fade);
                }
                const auto color=fitted ? patch.bgr : cell.bgr;
                samples.push_back({world,color,fade});
                if (objects) {
                    Splat g{world[0],world[1],world[2],b.class_id==0?.074f:.05f,
                            color[2],color[1],color[0]};
                    if (dynamic && b.class_id!=0) g.radius=b.class_id==1 ? .039f : .044f;
                    g.opacity=uchar(std::min(235,95+cell.support*32)*fade);
                    if (fitted) {
                        const auto& n=patch.normal;
                        const cv::Vec3f local(c*n[0]-s*n[1],s*n[0]+c*n[1],n[2]);
                        const auto& t=pose.transform;
                        auto component=[&](int row) {
                            const float dot=cv::Vec3f(&t[4*row]).dot(local);
                            return std::clamp(cvRound(127*dot),-127,127);
                        };
                        g.nx=component(0);
                        g.ny=component(1);
                        g.nz=component(2);
                        g.normal_scale=patch.thickness;
                    } else {
                        // Approximate shell tangent using the closest normalized box face.
                        int axis=0;
                        for (int a=1;a<3;++a) if (std::abs(q[a])/size[a]>std::abs(q[axis])/size[axis]) axis=a;
                        g.nx=axis==2?0:cvRound(127*(axis==0?std::cos(yaw):-std::sin(yaw)));
                        g.ny=axis==2?0:cvRound(127*(axis==0?std::sin(yaw):std::cos(yaw)));
                        g.nz=axis==2?127:0;
                        g.normal_scale=.55f;
                    }
                    object.model.push_back(g);
                }
                reused += age > 0;
            }
        }
        // Preserve dormant IDs through one or two missed detections. No
        // current box means no rendering. Reacquisition still needs the
        // same class, size, orientation and a consistent trajectory.
        if (dynamic) for (auto& entry:tracks_) {
            auto& old=entry.second;
            if (!old.samples.empty() && !next.count(entry.first) &&
                pose.frame_id-old.last_frame<=2 && pose.frame_id-old.last_frame<uint64_t(frames) &&
                pose.timestamp_ns-old.last_ns<300000000ULL)
                next.emplace(entry.first,std::move(old));
        }
        tracks_ = std::move(next);
        return reused;
    }
};

} // namespace lidar_core::nodes::view
