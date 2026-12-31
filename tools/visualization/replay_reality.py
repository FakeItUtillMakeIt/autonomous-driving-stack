"""Run an isolated six-camera replay. Each invocation gets a fresh map and output directory."""
import argparse
import json
import re
import statistics
import sqlite3
import subprocess
import tempfile
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def check_exposure_order(path, frames):
    """RVENV002 gains are indexed by manifest slot, not camera name."""
    with path.open('rb') as stream:
        if stream.read(8) != b'RVENV002':
            return
    report = path.parent/'metrics.json'
    if not report.is_file():
        raise ValueError('Timed exposure needs the camera order from the adjacent metrics.json')
    order = json.loads(report.read_text()).get('order', [])
    if len(order) != 6 or len(set(order)) != 6 or any(
            [c['name'] for c in f['cameras']] != order for f in frames):
        raise ValueError('Camera order differs from the timed exposure calibration')


def snapshot_map(source, destination, frame):
    """Snapshot the previous map, including committed WAL pages. Never extend the source."""
    with closing(sqlite3.connect(source.resolve().as_uri()+"?mode=ro", uri=True)) as old:
        with closing(sqlite3.connect(destination)) as new:
            old.backup(new)
            meta = new.execute("SELECT version,frame FROM metadata WHERE id=1").fetchone()
            if meta != (1, frame):
                raise ValueError("Map version or coordinate frame mismatch")
            return new.execute("SELECT coalesce(max(run),0) FROM poses").fetchone()[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", nargs="?", type=Path, default=ROOT/"data/replay/fusion/scene-0103")
    parser.add_argument("--version", choices=(10,11,12,13,14,15,20,21,22,23,24,25,30,31,32,33,34,35,40,41,42,43,44,45,50,51,52,53,54,55,56,57,58,59,60), type=int, default=60)
    parser.add_argument("--native", action="store_true", help="Render the entire scene at 1280x720")
    parser.add_argument("--render-width", type=int, choices=(800, 960, 1120, 1280),
                        help="Override native RVGS display width (16:9), keeping sensor resolution unchanged")
    parser.add_argument("--fast", action="store_true",
                        help="Use the lightweight renderer. Add --incremental-map to keep map fusion")
    parser.add_argument("--depth518", action="store_true", help="Use the larger depth engine")
    parser.add_argument("--hd", action="store_true", help="Native 1080p with 518 depth")
    parser.add_argument("--matched", action="store_true", help="One output per input, no interpolation")
    parser.add_argument("--capture", action="store_true", help="Export training samples using V1.2")
    parser.add_argument("--capture-scene", action="store_true", help="Export multi-view samples from V2.5")
    parser.add_argument("--out", type=Path, help="New directory only, defaults to a temporary directory")
    parser.add_argument("--capture-images", action="store_true", help="Export full V3.5 anchors for image supervision")
    raster=parser.add_mutually_exclusive_group()
    raster.add_argument("--atomic", action="store_true", help="Use original CUDA rasterizer")
    raster.add_argument("--tiled", action="store_true", help="Use V3.5+ tile bins")
    parser.add_argument("--gpu-decoder", action="store_true", help="Use V3.5+ CUDA decoder")
    parser.add_argument("--cpu-decoder", action="store_true", help="Use reference CPU neural predictions")
    parser.add_argument("--export-depth-stride", type=int, metavar="N",
                        help="Save final six camera Z grids every N frames for independent scoring")
    parser.add_argument("--capture-clock", action="store_true", help="Dispatch at LiDAR acquisition intervals")
    parser.add_argument("--dump-cameras", action="store_true")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--layers", type=Path, help="Matched neural scene layers")
    source.add_argument("--gaussian-scene", type=Path, help="Native RVGS v1, v2 or height-aligned v3 scene")
    parser.add_argument("--gaussian-background", choices=("distant", "black", "online"),
                        help="Fill unobserved regions with distant camera rays (default), black or online RGB")
    parser.add_argument("--gaussian-refine", action="store_true",
                        help="Blend depth-verified road observations and interpolate RVGS instance poses")
    parser.add_argument("--gaussian-quality", type=int, choices=range(73, 80),
                        help="Cumulative native refinement stage. For V7.5+ use the refitted vehicle RVGS.")
    parser.add_argument("--articulation", type=Path, help="Baked nonrigid actor offsets")
    parser.add_argument("--online-balanced", action="store_true",
                        help="Use 768x432 environment and native HUD with online incremental mapping")
    parser.add_argument("--resume-map", type=Path,
                        help="Continue an existing SQLite map in a new output directory")
    parser.add_argument("--incremental-map", action="store_true",
                        help="Persist measured RGB and occupancy tiles and render rolling surface splats")
    parser.add_argument("--vehicle-textures", type=Path, help="Baked vehicle-local multi-view texture atlas")
    parser.add_argument("--static-textures", type=Path, help="Calibrated static texture atlas for aligned RVGS v3")
    parser.add_argument("--texture-history", action="store_true",
                        help="Reproject recent static RGB-D observations into native quality 79")
    parser.add_argument("--live-actors", action="store_true", help="Drive layered RVGS v2/v3 actors from current tracks")
    parser.add_argument("--static-budget", type=int, help="GPU static page budget, rounded down to 4096")
    parser.add_argument("--environment", type=Path, help="Fitted direction map and camera gains")
    parser.add_argument("--azimuth", type=float)
    parser.add_argument("--orbit-dps", type=float, help="Rotate the camera around the ego in degrees per second")
    parser.add_argument("--orbit-clearance", type=float, default=0,
                        help="Fade nearby static occluders in an external follow view (0..8 metres, default off)")
    parser.add_argument("--ego-lighting", action="store_true",
                        help="Use surrounding light and antialias the exterior ego model")
    parser.add_argument("--temporal-covariance", action="store_true")
    parser.add_argument("--interactive", action="store_true", help="Open the native viewer, V toggles virtual view")
    parser.add_argument("--perception", action="store_true",
                        help="Overlay live occupancy, tracks and planning on the rendered scene")
    parser.add_argument("--virtual", action="store_true")
    args = parser.parse_args()
    if args.resume_map and (not args.incremental_map or not args.resume_map.is_file()):
        parser.error("--resume-map needs an existing database and --incremental-map")
    if args.online_balanced and args.native:
        parser.error("Choose either --online-balanced or --native")
    if args.gaussian_quality is not None:
        args.gaussian_refine=True
    if args.gaussian_refine and (not args.gaussian_scene or args.gaussian_background not in (None, "distant")):
        parser.error("--gaussian-refine requires --gaussian-scene and the distant background")
    if args.gaussian_background and not args.gaussian_scene:
        parser.error("--gaussian-background requires --gaussian-scene")
    if args.gaussian_scene and (args.version < 58 or args.capture or args.capture_scene or args.capture_images
                                or args.virtual or not args.gaussian_scene.is_file()):
        parser.error("Expected an existing RVGS scene with V5.8+ reality replay")
    if (args.dump_cameras or args.layers) and (args.interactive or args.virtual or args.capture or
            args.capture_scene or args.capture_images or not args.matched or args.version < 58):
        parser.error("Neural layers require matched V5.8+")

    if args.export_depth_stride is not None and args.export_depth_stride<1:
        parser.error("--export-depth-stride must be positive")
    if sum((args.capture,args.capture_scene,args.capture_images))>1:
        parser.error("Select one training export")
    version = 12 if args.capture else 25 if args.capture_scene else 35 if args.capture_images else args.version
    if args.cpu_decoder and args.gpu_decoder:
        parser.error("Select one decoder")
    if version<35 and (args.tiled or args.gpu_decoder):
        parser.error("Tile and GPU decoder options require V3.5+")
    scene = args.scene.resolve()
    manifest = scene/"cameras.json"
    frames = json.loads(manifest.read_text())["frames"]
    if not frames or not all(len(f["cameras"])==6 for f in frames):
        raise ValueError("Expected synchronized six-camera frames")
    if args.environment and args.environment.is_file():
        check_exposure_order(args.environment, frames)
    if not (scene/"poses.csv").is_file() or not (scene/"pointcloud").is_dir():
        raise ValueError("Missing poses or LiDAR folder")
    if args.out:
        dest=args.out.resolve()
        dest.mkdir(parents=True, exist_ok=False)
    else:
        dest=Path(tempfile.mkdtemp(prefix="reality-"))
    print(dest, flush=True)
    preset="pipeline_reality_v3.json" if version>=30 else "pipeline_reality_view.json"
    if version>=40:
        preset="pipeline_reality_v4.json"
    config=json.loads((ROOT/"config/visualization"/preset).read_text())
    if version>=41:
        config["pipeline"]["id"]=f"reality_v{version}"
    by_id={n["id"]:n["params"] for n in config["nodes"]}
    for p in by_id.values():
        for key,val in list(p.items()):
            if key in ("camera_manifest","timestamp_manifest"):
                p[key]=str(manifest)
            elif isinstance(val,str) and val.startswith(("../model/","../assets/")):
                p[key]=str(ROOT/val[3:])
    by_id["source"].update(input_path=str(scene/"pointcloud"),replay_hz=10 if version>=15 else 0)
    if args.capture_clock:
        by_id["source"].update(replay_hz=0, replay_clock=str(manifest))
    by_id["pose_estimator"]["pose_file"]=str(scene/"poses.csv")
    by_id["rolling"].update(map_frame=scene.name+"/lidar-0",global_map_path=str(dest/"map.sqlite3"))
    m,v=by_id["map"],by_id["map_vis"]
    if args.export_depth_stride:
        m.update(surface_dump_dir=str(dest/"depth"),surface_dump_stride=args.export_depth_stride)
    m.update(reality_version=version,input_paced=version>=15)
    if 24<=version<=25:
        config["edges"].append({"from":"fusion","to":"map"})
    if args.depth518 or args.hd:
        m["depth_engine"]=str(ROOT/"model/depth_anything_v2/depth_v2_small_518.plan")
    if version<20:
        m.pop("gaussian_network")
    if args.atomic:
        m["tiled_raster"]=False
    if args.cpu_decoder:
        m["gpu_decoder"]=False
    if args.capture_scene or args.capture_images:
        m["multiview_training_file"]=str(dest/"observations.bin")
    if args.capture:
        m["gaussian_training_file"]=str(dest/"samples.bin")
    v.update(view3d_taa=version>=13,view3d_freshness=version>=15,
             video_path_3d=str(dest/"view.mp4"))
    if version<14:
        v.pop("view3d_vehicle_asset")
    if version<15 or args.native:
        v.update(view3d_environment_height=0)
    if version<15:
        v.update(view3d_delay_ms=175)
        if not args.native:
            v.update(render3d_width=960,render3d_height=540)
    if args.fast:
        if (args.native and version<40) or args.hd or args.depth518 or version<21:
            parser.error("--fast requires V2.1+ and 294 depth. --fast --native requires V4.")
        removed=set() if args.incremental_map else {"static_cloud","rolling"}
        config["nodes"]=[n for n in config["nodes"] if n["id"] not in removed]
        config["edges"]=[e for e in config["edges"] if not removed.intersection((e["from"],e["to"]))]
        v.update(view3d_local_map=False,view3d_environment_height=360,view3d_delay_ms=195)
        m.update(reuse_background=False)
        if version>=40:
            # Keep measured low-latency settings in sync with the native preset.
            m.update(gpu_decoder=False, tiled_raster=False)
            if args.native or version>=58:
                v.update(view3d_environment_height=0)
    if args.gpu_decoder:
        m["gpu_decoder"]=True
    if args.tiled:
        m["tiled_raster"]=True
    if args.hd:
        v.update(render3d_width=1920,render3d_height=1080,view3d_environment_height=0)
    if version>=31 and not args.matched:
        v.update(view3d_adaptive_delay=True,view3d_delay_ms=145,view3d_history=2)
    if version>=58:
        v.update(view3d_delay_ms=103)
    if args.matched:
        v.update(view3d_render_hz=0,video_fps=10)
    if args.interactive:
        v["view3d_interactive"]=True
    if args.temporal_covariance:
        m["temporal_covariance"]=True
    if args.dump_cameras:
        (dest/"cameras").mkdir()
        v["view3d_camera_dump"]=str(dest/"cameras")
    if args.layers:
        v["view3d_neural_layers"]=str(args.layers.resolve())
    if args.gaussian_scene:
        v.update(view3d_gaussian_scene=str(args.gaussian_scene.resolve()),
                 view3d_gaussian_background=args.gaussian_background or "distant", view3d_device="cuda",
                 view3d_environment_height=0)
    if args.render_width is not None:
        if not (args.native and args.gaussian_scene) or args.hd or args.matched or args.layers:
            parser.error("--render-width requires native RVGS playback without HD, matched mode or neural layers")
        v.update(render3d_width=args.render_width, render3d_height=args.render_width*9//16)
    if args.gaussian_refine:
        v["view3d_gaussian_refine"]=True
        if args.gaussian_quality is not None:
            v["view3d_gaussian_quality"]=args.gaussian_quality
        m["road_history_frames"]=36
        if not args.matched:
            # Leave room for the adjacent capture even when the producer is faster
            # than the display clock for a few consecutive frames.
            v.update(view3d_delay_ms=190,view3d_adaptive_delay=False,view3d_history=4)
        if args.fast:
            m["native_context_only"]=True
            for key in ("gaussian_network", "dense_splat_budget", "dense_keyframes", "vehicle_texture_frames"):
                m.pop(key, None)
    if args.incremental_map:
        if version<58 or (args.gaussian_scene and not (args.fast and args.gaussian_refine)):
            parser.error("--incremental-map requires V5.8+, with --fast and refinement for RVGS")
        # Keep the asynchronous writer even with the lightweight native renderer.
        by_id["rolling"].update(surface_budget=32768, photometric_fit=False, photometric_cuda=False,
                                photometric_keyframes=0, texture_keyframes=0)
        v.update(view3d_local_map=True, view3d_incremental_splats=bool(args.gaussian_scene))
    if args.online_balanced:
        if (not args.incremental_map or args.gaussian_scene or not args.fast or args.matched
                or args.virtual or args.hd or args.layers or args.dump_cameras):
            parser.error("--online-balanced needs --fast --incremental-map without a prerecorded scene")
        m.update(dense_splat_budget=24000, dense_keyframes=3)
        v.update(render3d_width=1280, render3d_height=720, view3d_environment_height=432,
                 view3d_delay_ms=210, view3d_adaptive_delay=False, view3d_history=4)
    if args.vehicle_textures:
        if args.gaussian_quality != 79 or not args.vehicle_textures.is_file():
            parser.error("--vehicle-textures requires an atlas file and --gaussian-quality 79")
        v["view3d_vehicle_textures"] = str(args.vehicle_textures.resolve())
    if args.static_textures:
        if args.gaussian_quality != 79 or not args.static_textures.is_file():
            parser.error("--static-textures requires an atlas file and --gaussian-quality 79")
        v["view3d_static_textures"] = str(args.static_textures.resolve())
    if args.texture_history:
        if args.gaussian_quality != 79:
            parser.error("--texture-history requires --gaussian-quality 79")
        v["view3d_texture_history"]=True
    if args.live_actors:
        if (args.gaussian_quality or 0)<76 or not m.get("use_tracks"):
            parser.error("--live-actors requires tracking and --gaussian-quality >=76")
        v["view3d_live_actors"]=True
    if args.static_budget is not None:
        if not args.gaussian_scene or not 4096<=args.static_budget<=10000000:
            parser.error("--static-budget requires RVGS and 4096..10000000 splats")
        v["view3d_static_budget"]=args.static_budget
    if args.articulation:
        if not args.gaussian_refine or not args.articulation.is_file():
            parser.error("--articulation requires native refinement and a motion file")
        v["view3d_articulation_file"]=str(args.articulation.resolve())
    if args.environment:
        if (args.gaussian_quality or 0)<76 or not args.environment.is_file():
            parser.error("--environment requires a fitted environment and --gaussian-quality >=76")
        v["view3d_environment_file"]=str(args.environment.resolve())
    if args.azimuth is not None:
        v["view3d_azimuth"]=args.azimuth
    if args.orbit_dps is not None:
        v.update(view3d_auto_rotate=True, view3d_orbit_dps=args.orbit_dps)
    if args.ego_lighting:
        if not args.gaussian_refine or not v.get("view3d_vehicle_asset") or not v.get("view3d_ego_vehicle"):
            parser.error("--ego-lighting requires a visible ego vehicle asset and native refinement")
        v["view3d_ego_lighting"] = True
    if args.orbit_clearance:
        if not args.gaussian_refine or not 0 < args.orbit_clearance <= 8:
            parser.error("--orbit-clearance needs native Gaussian refinement and 0..8 metres")
        v["view3d_orbit_clearance"] = args.orbit_clearance
    if args.perception:
        v.update(view3d_perception=True, view3d_path_only=False)
    if args.virtual:
        v.update(view3d_virtual=True, view3d_perception=True)
    previous_run = 0
    if args.resume_map:
        previous_run = snapshot_map(args.resume_map, dest/"map.sqlite3", by_id["rolling"]["map_frame"])
    (dest/"run.json").write_text(json.dumps(config,indent=2)+"\n")
    with (dest/"run.log").open("w") as log:
        subprocess.run([ROOT/"build/driving_app","--config","run.json"],cwd=dest,
                       check=True,stdout=log,stderr=subprocess.STDOUT)
    text=(dest/"run.log").read_text(errors="replace")
    if "[error]" in text or not (dest/"view.mp4").stat().st_size:
        raise RuntimeError("Inspect "+str(dest/"run.log"))
    inferred=re.findall(r"\[GaussianHead\] frame=(\d+) predicted=(\d+)",text)
    if m.get("native_context_only"):
        contexts=re.findall(r"\[NativeContext\] frame=(\d+) cameras=6",text)
        if len(contexts)!=len(frames) or inferred:
            raise RuntimeError("Incomplete RVGS context or unexpected online decoder. Inspect "+str(dest/"run.log"))
    elif version>=20 and (len(inferred)!=len(frames) or not any(int(n) for _,n in inferred)):
        raise RuntimeError("Missing Gaussian predictions. Inspect "+str(dest/"run.log"))
    if args.incremental_map:
        with closing(sqlite3.connect((dest/"map.sqlite3").as_uri()+"?mode=ro", uri=True)) as db:
            counts = {name: db.execute("SELECT count(*) FROM "+name).fetchone()[0]
                      for name in ("tiles", "geometry_tiles", "rgb_tiles")}
            stored = db.execute("SELECT frame,stamp_ns FROM poses WHERE run=? ORDER BY frame",
                                (previous_run+1,)).fetchall()
        expected = [(f["frame_id"], f["lidar_timestamp"]*1000) for f in frames]
        if stored != expected or not all(counts.values()):
            raise RuntimeError(f"Incomplete incremental map, {len(stored)} poses, tiles {counts}")
        print("Global map", dict(run=previous_run+1, poses=len(stored), **counts))
    if args.live_actors:
        matches = re.findall(r"\[LiveActors\] frame=(\d+) tracks=(\d+) matched=(\d+) samples=(\d+)", text)
        if [int(row[0]) for row in matches] != [frame["frame_id"] for frame in frames]:
            raise RuntimeError("Missing live actor update")
        print("Live tracks, matches, RGB-D samples", [sum(map(int, col)) for col in list(zip(*matches))[1:]])
    if args.perception:
        received = list(map(int, re.findall(r"\[Perception\] frame=(\d+) occ=true", text)))
        if received != [frame["frame_id"] for frame in frames]:
            raise RuntimeError("Incomplete occupancy overlay. Inspect "+str(dest/"run.log"))
        print(f"Occupancy {len(received)}/{len(frames)}")
    for line in text.splitlines():
        if "[FreeView] maps=" in line:
            print(line)
    elapsed=sorted(map(float,re.findall(r"\[ReplayLatency\].*?total_ms=([\d.]+)",text)))
    if elapsed:
        print(f"First writes {len(elapsed)}/{len(frames)}, mean {statistics.mean(elapsed):.2f} ms,"
              f" P95 {statistics.quantiles(elapsed,n=100,method='inclusive')[94] if len(elapsed)>1 else elapsed[0]:.2f} ms")
    print(dest/"view.mp4")


if __name__=="__main__":
    main()
