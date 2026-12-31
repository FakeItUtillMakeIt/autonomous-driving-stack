"""Optional PyTorch/gsplat tests. The geometry tests run on CPU."""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
try:
    import cv2
    import numpy as np
    import torch

    from tools.reconstruction.articulation import interpolate, joint_transforms, limbs, skin
    from tools.reconstruction.environment import directions, fit
    from tools.reconstruction import exposure, registration
    from tools.reconstruction.harmonize import regularize
    from tools.reconstruction.joint import adapt, objective, refine_table
    from tools.reconstruction.static_detail import Detail, elevated
    from tools.reconstruction.joint_views import Environment, H, STEP, W, ray_grid
    from tools.reconstruction.compare_joint import Scores
    from tools.reconstruction.compare_quality import luma_ssim, paired
    from tools.reconstruction.dataset import camera_matrices, corridor, load_registration, observations
    from tools.reconstruction.export_native import export
    from tools.reconstruction.multiview import (add_layer, camera_rays, consistent, fuse, neighbors,
                                                 select_depth, sweep)
    from tools.reconstruction.quality import Capture, Cloud, corrected, visible
    from tools.reconstruction.refine_actors import Recording, Trajectory
    from tools.reconstruction.refine_geometry import consensus, groups, neighborhood, warp_loss, zbuffers
    from tools.reconstruction.refine_static import adapt_static, frustum, gradient_loss, plane_anchors
    from tools.reconstruction.refine_surface import SURFACE, augment, read_surface, select_points
    from tools.reconstruction.refine_texture import align, training_paths, visibility
    from tools.reconstruction import refine_vehicles
    from tools.reconstruction import vehicle_textures
    from tools.reconstruction import facade_texture, ground_texture, height_alignment, static_textures
    from tools.reconstruction.refine_overhead import support as overhead_support
    from tools.reconstruction.score_static_textures import accumulate as accumulate_static, scores as static_scores
    from tools.reconstruction.scene import frame_model, place
    from tools.reconstruction.surface_backdrop import HEIGHT, WIDTH, shell_bins, shell_colors
    from tools.visualization.export_global_map import write_ply_header
    from tools.reconstruction.layers import exposure_pose, load_layers, move_returns, quaternion_poses
    from tools.nuscenes.prepare_continuous import actor_layer
except ModuleNotFoundError as error:
    if error.name not in ('torch', 'gsplat', 'cv2', 'numpy', 'scipy'):
        raise
    if __name__ == '__main__':
        sys.exit(77)
    raise unittest.SkipTest('Requires the offline 3DGS environment') from error


class Quality(unittest.TestCase):
    def test_registration_pixel_jacobian_and_robust_fit(self):
        rng = np.random.default_rng(7)
        points = rng.uniform([-3, -2, 6], [3, 2, 20], (180, 3))
        k = np.array([[600., 0., 400.], [0., 600., 225.], [0., 0., 1.]])
        intrinsics = np.repeat(k[None], len(points), axis=0)
        uv, jac = registration.linearize(points, intrinsics)
        for direction in np.eye(6):
            shift = direction*1.e-7
            p = registration.Rotation.from_rotvec(shift[3:]).apply(points)+shift[:3]
            actual, _ = registration.linearize(p, intrinsics)
            np.testing.assert_allclose((actual-uv)*1.e7, jac @ direction, atol=5.e-5)
        target = uv+jac @ np.array([.01, 0., 0., 0., .002, 0.])
        target[:8] += 8
        obs = np.column_stack((np.zeros((len(points), 2)), points, target))
        rows = np.vstack([obs, obs+np.array([12, 0, 0, 0, 0, 0, 0])])
        correction, _ = registration.fit_lens(rows, np.arange(3)*100000,
                                               np.repeat(k[None], 3, axis=0), np.zeros((3, 6)))
        predicted = jac @ correction[1]
        self.assertLess(np.median(np.linalg.norm(target-uv-predicted, axis=1)), .25)
        self.assertLessEqual(np.linalg.norm(correction[:, 3:], axis=1).max(), .006001)

    def test_registration_time_derivative_ignores_capture_gaps(self):
        frames = [dict(cameras=[dict(timestamp=t, projection=np.eye(3, 4).flatten())]*6)
                  for t in (0, 100000, 900000)]
        poses = np.tile(np.eye(4), (3, 1, 1))
        poses[:, 0, 3] = [0., 1., 5.]
        _, _, motion = registration.clocks(frames, poses)
        np.testing.assert_allclose(motion[:, 0, 0], [-10., -10., 0.])
        frames[-1] = frames[1]
        with self.assertRaises(ValueError):
            registration.clocks(frames, poses)

    def test_registration_requires_matching_exposures_and_bounded_camera_local_delta(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene = Path(tmp)
            order = list('abcdef')
            cameras = [dict(name=name, timestamp=1, projection=np.eye(3, 4).flatten().tolist())
                       for name in order]
            frame = dict(cameras=cameras, lidar_timestamp=2)
            (scene/'cameras.json').write_text(json.dumps(dict(scene='one', frames=[frame])))
            np.savetxt(scene/'poses.csv', [np.r_[0, np.eye(3, 4).flatten()]])
            model = SimpleNamespace(aligned=True, poses=np.zeros((1, 1, 7)))
            delta = np.zeros((6, 6))
            delta[2, 1] = .02
            data = dict(version=1, scene='one', order=order, holdout=10, lidar_us=[2], exposure_us=[1]*6,
                        projection=[c['projection'] for c in cameras], poses=[np.eye(3, 4).tolist()],
                        static_z=[0.], camera_delta=delta.tolist())
            path = scene/'registration.json'
            path.write_text(json.dumps(data))
            corrections = load_registration(path, scene, model, 10)
            _, view = camera_matrices(cameras[2], np.eye(4), .5, corrections)
            self.assertAlmostEqual(view[1, 3], .02)
            for bad in (dict(holdout=5), dict(exposure_us=[2]*6), dict(static_z=[.1]),
                        dict(camera_delta=(delta*4).tolist()), dict(camera_delta=(delta*np.nan).tolist())):
                path.write_text(json.dumps(dict(data, **bad)))
                with self.assertRaises(ValueError):
                    load_registration(path, scene, model, 10)

    def test_exposure_matches_static_depth_checked_unsaturated_patches(self):
        def camera(value, z=5, layer=0):
            return SimpleNamespace(camera='CAM_FRONT', k=np.eye(3), view=np.eye(4),
                                   depth=np.full((16, 16), z, 'f'), layer=np.full((16, 16), layer, 'u1'),
                                   rgb=np.full((16, 16, 3), value, 'u1'))

        source = exposure.patches(camera(80))
        dest = camera(100)
        ratio, count = exposure.match(source, exposure.patches(dest), dest)
        np.testing.assert_allclose(ratio, np.log(1.25), atol=1.e-6)
        self.assertEqual(count, 256)
        for dest in (camera(100, z=4), camera(100, layer=1), camera(255)):
            self.assertIsNone(exposure.match(source, exposure.patches(dest), dest))

    def test_exposure_interpolates_held_frames_but_respects_gaps(self):
        times = [0, 100000000, 200000000, 900000000]
        pairs = [(i, i+1, np.array([.25, -.4, .1]), 100) for i in (0, 12)]
        gains = exposure.solve(times, pairs)
        self.assertLess(exposure.agreement(pairs, gains)['mean_abs_log_rgb'], .1)
        self.assertGreater(gains[1, 0, 0], 1.05)
        self.assertLess(gains[1, 0, 1], .95)
        np.testing.assert_allclose(gains[3], 1.)
        np.testing.assert_allclose(gains[:, 2:], 1.)
        self.assertLessEqual(np.abs(np.log(gains)).max(), .140001)
        with self.assertRaises(ValueError):
            exposure.solve([1, 1], [])

    def test_distant_temporal_prior_ignores_changed_or_unobserved_directions(self):
        rgb = torch.full((2, 3, 4, 6), .25)
        rgb[1] += .05
        confidence = torch.ones_like(rgb[:, :1])
        self.assertGreater(regularize(rgb, confidence, rgb), 0)
        self.assertEqual(regularize(rgb, confidence*0, rgb), 0)
        rgb[1] += .3
        self.assertAlmostEqual(regularize(rgb, confidence, rgb).item(), 0.)

    def test_joint_sky_supervises_uncovered_pixels_and_respects_occlusion(self):
        z = torch.zeros(20, 30)
        rgb = torch.zeros(20, 30, 3)
        sky = torch.full_like(rgb, .3, requires_grad=True)
        alpha = torch.zeros_like(z)
        alpha[:, :10] = 1.
        loss = objective(rgb, alpha, z, sky, torch.full_like(rgb, .7), z, z)
        loss.backward()
        self.assertEqual(sky.grad[:, :10].abs().max(), 0)
        self.assertLess(sky.grad[:, 10:].sum(), 0)
        self.assertTrue(torch.isfinite(sky.grad).all())

    def test_joint_environment_wrap_clock_confidence_and_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'env.bin'
            (path.parent/'metrics.json').write_text('{"holdout": 10}')
            times = np.arange(STEP+1, dtype='<u8')
            body = np.zeros((3, H, W, 4), dtype='u1')
            body[0, :, 0, 2] = 255
            body[1, :, -1, 0] = 255
            body[..., 3] = 153
            path.write_bytes(struct.pack('<8s4I', b'RVENV001', len(times), W, H, STEP)+
                             times.tobytes()+np.ones(18, '<f4').tobytes()+body.tobytes())
            env = Environment(path, times, 10, device='cpu')
            grid = torch.tensor([[[[-W/(W+2), 0.], [W/(W+2), 0.]]]])
            sample = env.sample(STEP//2, grid)
            torch.testing.assert_close(sample[0, 0], torch.tensor([.15, 0., .15]), atol=2.e-5, rtol=0.)
            torch.testing.assert_close(sample[0, 0], sample[0, 1], atol=2.e-5, rtol=0.)
            sample.sum().backward()
            self.assertGreater(env.colors[1].grad.abs().sum(), 0)
            self.assertIsNone(env.colors[2].grad)
            env.save(path.parent/'out.bin')
            self.assertEqual(path.read_bytes(), (path.parent/'out.bin').read_bytes())
            timed = path.parent/'timed.bin'
            env.gains = np.ones((len(times), 6, 3), '<f4')
            env.gains[-1, 5] = [.9, 1., 1.1]
            env.save(timed)
            self.assertEqual(timed.read_bytes()[:8], b'RVENV002')
            np.testing.assert_array_equal(Environment(timed, times, 10, device='cpu').gains, env.gains)
            with timed.open('r+b') as stream:
                stream.seek(24+8*len(times))
                stream.write(struct.pack('<f', float('nan')))
            with self.assertRaisesRegex(ValueError, 'camera gains'):
                Environment(timed, times, 10, device='cpu')
            timed.write_bytes(timed.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError, 'dimensions'):
                Environment(timed, times, 10, device='cpu')
            for clock, stride in ((times+1, 10), (times, 5)):
                with self.assertRaises(ValueError):
                    Environment(path, clock, stride, device='cpu')
            k = torch.tensor([[1., 0., .5], [0., 1., .5], [0., 0., 1.]])
            view = torch.eye(4)[[1, 2, 0, 3]]
            torch.testing.assert_close(ray_grid(k, view, 1, 1).flatten(), torch.tensor([0., -.68]))

    def test_batched_trajectory_matches_individual_and_protects_background(self):
        tr = Trajectory([0, 500000000], 4, device='cpu')
        with torch.no_grad():
            tr.raw.uniform_(-.4, .4)
        table = torch.zeros(4, 7)
        table[:, 3] = 1
        table[0, 2] = -.15
        corrected_table, penalty = refine_table(tr, table, torch.tensor([1, 3]), 123456)
        torch.testing.assert_close(corrected_table[[0, 2]], table[[0, 2]])
        for i in (1, 3):
            expected, _ = tr.at(table[i], i, 123456000)
            torch.testing.assert_close(corrected_table[i], expected)
        (corrected_table.sum()+penalty).backward()
        self.assertEqual(tr.raw.grad[[0, 2]].abs().sum(), 0)
        self.assertGreater(tr.raw.grad[[1, 3]].abs().sum(), 0)

    @patch('tools.reconstruction.quality.gpu', lambda a: torch.as_tensor(a, dtype=torch.float32))
    def test_joint_split_reallocates_static_only_and_keeps_moments(self):
        model = Recording.__new__(Recording)
        model.ids = np.array([0]*80+[1, 2])
        model.geom = model.sh = np.arange(82)
        data = torch.zeros(82, 23)
        data[:, 3] = 1
        data[:, 7:10] = np.log(.1)
        data[5, 10] = -9
        cloud = Cloud(data, torch.zeros(82, 6), torch.tensor(model.ids))
        cloud.count[:] = 8
        cloud.first[:, 0] = torch.arange(82)
        cloud.importance[[1, 2, 81]] = torch.tensor([1., 3., 4.])
        result = adapt(model, cloud, torch.zeros_like(cloud.count), 80)
        self.assertEqual(result, dict(pruned=1, split=1, static=80))
        self.assertEqual(model.geom[-2:].tolist(), [80, 81])
        self.assertNotIn(5, model.geom)
        self.assertEqual(list(model.geom).count(2), 2)
        np.testing.assert_array_equal(cloud.first[:, 0].numpy(), model.geom)
        self.assertEqual(cloud.importance.sum(), 0)

    def test_detail_observes_only_visible_static_projections(self):
        detail = Detail(SimpleNamespace(offset=5, count=torch.zeros(6)))
        xyz = torch.tensor([[5., 5., 5.], [10., 10., 10.], [-1., 0., 5.],
                            [15., 15., 5.], [20., 20., 5.], [5., 5., 5.]])
        z = torch.full((8, 8), 5.)
        alpha = torch.ones_like(z)
        alpha[3, 3] = .1
        mask = torch.ones_like(z, dtype=torch.bool)
        mask[4, 4] = False
        detail.observe(torch.arange(6), xyz, torch.eye(3, 4), z*.02, z, alpha, mask)
        torch.testing.assert_close(detail.support, torch.tensor([1., 0., 0., 0., 0.]))
        self.assertAlmostEqual(detail.error.sum().item(), .1)

    def test_detail_height_mask_uses_aligned_route_and_never_enables_actors(self):
        with tempfile.TemporaryDirectory() as tmp:
            pose = np.eye(4)[:3].reshape(-1)
            np.savetxt(Path(tmp)/'poses.csv', np.array([np.r_[0, pose], np.r_[1, pose]]))
            model = SimpleNamespace(ids=np.array([0, 0, 1]), poses=np.zeros((2, 2, 7)),
                                    geom=np.array([[0., 0., 1.], [0., 0., 2.], [0., 0., 3.]]))
            model.poses[:, 0, 2] = -1.
            np.testing.assert_array_equal(elevated(Path(tmp), model, 2, .7), [False, True, False])
            with self.assertRaisesRegex(ValueError, 'No static'):
                elevated(Path(tmp), model, 2, 2.)

    @patch('tools.reconstruction.quality.gpu', lambda a: torch.as_tensor(a, dtype=torch.float32))
    def test_detail_splits_repeated_errors_within_budget_and_keeps_actors(self):
        model = Recording.__new__(Recording)
        model.ids = np.array([0]*5+[2])
        model.geom = model.sh = np.arange(6)
        data = torch.zeros(6, 23)
        data[:, 3] = 1
        data[:, 7:10] = np.log(.1)
        cloud = Cloud(data, torch.zeros(6, 6), torch.tensor(model.ids))
        cloud.count[:5] = 10
        detail = Detail(cloud)
        detail.support[:] = torch.tensor([1, 5, 5, 5, 6])
        detail.error[:] = torch.tensor([.3, .2, .6, .01, .4])
        event = detail.split(model, cloud, 1)
        self.assertEqual(event['eligible'], 3)
        self.assertEqual(event['split'], 1)
        self.assertFalse(detail.collect)
        np.testing.assert_array_equal(model.geom, [0, 1, 2, 3, 4, 2, 5])
        self.assertEqual(cloud.offset, 6)
        self.assertEqual(cloud.count[-1], 0)
        self.assertEqual(cloud.ids[-1], 2)

    def test_detail_does_not_fit_dynamic_pixels_into_the_background(self):
        detail = Detail(SimpleNamespace(offset=1, count=torch.zeros(1)), collect=False)
        rgb = torch.full((32, 32, 3), .4, requires_grad=True)
        layer = torch.zeros((32, 32))
        layer[16, 16] = 1
        loss = detail.loss(rgb, layer, layer, torch.zeros_like(rgb), layer, layer,
                           SimpleNamespace(camera='CAM_FRONT'), None, None, None)
        loss.backward()
        self.assertEqual(rgb.grad[16, 16].abs().sum(), 0)
        self.assertGreater(rgb.grad[2, 2].abs().sum(), 0)

    def test_joint_metrics_include_holes_and_report_missing_vehicle_support(self):
        depth = np.zeros((20, 20), 'f')
        rgb = np.zeros((20, 20, 3), 'f')
        item = SimpleNamespace(rgb=np.full_like(rgb, 255), depth=depth, layer=depth)
        scores = Scores()
        scores.add(item, rgb, depth, depth, rgb+1)
        report = scores.report()
        self.assertEqual(report['raw_psnr_db'], 0)
        self.assertAlmostEqual(report['full']['luma_ssim'], 1)
        self.assertIsNone(report['vehicle_hits']['psnr_db'])
        self.assertEqual(report['upper']['pixels'], 200)
        self.assertEqual(report['lower']['pixels'], 200)
        self.assertIsNone(report['far_static_hits']['psnr_db'])

    def test_height_graph_uses_overlap_and_interpolates_missing_scans(self):
        y, x = np.mgrid[-3:3:.30, 4:9:.30]
        cells = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, -1.8)))
        xyz = np.vstack((cells, cells+[0, 0, 4], [0, 0, -1.8]))
        pose = np.eye(4)[:3]
        scans = {}
        for i in (0, 2, 3, 4):
            scan = xyz.copy()
            scan[:, 2] -= i*.04
            scan[:20, 2] += .1*i
            scans[i] = height_alignment.road_cells(scan, pose, 1.8)
            self.assertEqual(len(scans[i][0]), len(cells))
        route = np.zeros((5, 3))
        edges = list(height_alignment.constraints(scans, route))
        self.assertEqual(len(edges), 6)
        self.assertFalse(any(1 in row[:2] for row in edges))
        # One incorrect constraint must not drag the unobserved frame with it.
        offsets = height_alignment.solve_offsets(edges+[(0, 4, .70, 22.)], len(route))
        np.testing.assert_allclose(offsets, np.arange(5)*.04, atol=.002)
        self.assertEqual(offsets[0], 0.)
        route[-1, 0] = 16.
        self.assertTrue(all(j != 4 for _, j, *_ in height_alignment.constraints(scans, route)))
        pair = height_alignment.solve_offsets([(0, 1, .05, 60.)], 2)
        np.testing.assert_allclose(pair, [0., .05], atol=.001)
        for bad in ([], [(2, 1, 1, 1)], [(0, 5, .3, 1)], [(0, 2, np.nan, 1)],
                    [(1, 2, 0, 0)], [(0, 1.5, .02, 10.)]):
            with self.assertRaises(ValueError):
                height_alignment.solve_offsets(bad, 5)

    def test_aligned_rvgs_restricts_static_transform_and_requires_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'map.rvgs'
            header = struct.pack('<8s4I2Q2I2B', b'RVGS0003', 2, 2, 2, 4, 11, 12, 0, 1, 0, 1)
            poses = np.zeros((2, 2, 7), '<f4')
            poses[:, :, 3] = 1.
            poses[1, 0, 2] = -1.
            poses[1, 1, 2] = 4.
            body = np.zeros((2, 22), '<f4').tobytes()
            path.write_bytes(header+poses.tobytes()+body)
            with self.assertRaises(ValueError):
                Recording(path)
            model = Recording(path, allow_aligned=True)
            self.assertTrue(model.aligned)
            np.testing.assert_array_equal(model.poses, poses)
            data = torch.zeros(2, 23)
            data[:, 3] = 1
            cloud = Cloud(data, torch.zeros(2, 6), torch.tensor([0, 1]))
            cloud.count[0] = 1
            target = path.with_name('new.rvgs')
            model.save(target, cloud, static=True)
            saved = Recording(target, allow_aligned=True)
            np.testing.assert_array_equal(saved.poses, poses)
            cloud.count[1] = 1
            cloud.data[:, 0] = torch.tensor([2., 3.])
            joint = path.with_name('joint.rvgs')
            self.assertEqual(model.save(joint, cloud, joint=True), 2)
            saved = Recording(joint, allow_aligned=True)
            np.testing.assert_array_equal(saved.geom[:, 0], [2., 3.])
            np.testing.assert_array_equal(saved.poses, poses)
            cloud.ids[1] = 0
            with self.assertRaises(ValueError):
                model.save(path.with_name('wrong.rvgs'), cloud, joint=True)
            for i, col in ((0, 2), (1, 0), (1, 1), (1, 4)):
                broken = poses.copy()
                broken[i, 0, col] = .25
                path.write_bytes(header+broken.tobytes()+body)
                with self.assertRaises(ValueError):
                    Recording(path, allow_aligned=True)

    def test_static_keyframes_preserve_per_lens_spacing_and_exclude_repeats(self):
        poses = np.repeat(np.eye(4)[None, :3], 4, axis=0)
        poses[1:, 0, 3] = [.2, 3.2, 3.4]
        poses[-1, :2, :2] = [[0, -1], [1, 0]]
        keys = [(0, 'A', 5), (0, 'B', 5), (1, 'A', 6), (2, 'A', 7), (2, 'B', 5), (3, 'A', 8)]
        self.assertEqual(static_textures.choose(keys, poses, 3.), [0, 1, 3, 5])
        with self.assertRaises(ValueError):
            static_textures.choose([], poses, 3.)

    def test_map_surfaces_reject_high_returns_and_leave_unseen_cells_unknown(self):
        y, x = np.mgrid[-2:2:.2, -2:2:.2]
        points = np.column_stack((x.ravel(), y.ravel(), np.full(y.size, -1.8)))
        cloud = np.vstack((points, points+[0, 0, .34], points+[0, 0, 2]))
        origin, ground, walls = static_textures.map_surfaces(cloud, np.zeros((1, 3)), 1.8)
        i, j = np.rint(-origin/static_textures.CELL).astype(int)
        self.assertAlmostEqual(float(ground[j, i]), -1.8, places=4)
        self.assertTrue(np.isnan(ground[0, 0]))
        self.assertEqual(len(walls), 0)
        self.assertLessEqual(ground_texture.subdivisions(ground)**2*ground.size, ground_texture.MAX_TEXELS)
        with self.assertRaises(ValueError):
            static_textures.map_surfaces(points+[0, 0, 2], np.zeros((1, 3)), 1.8)

    def test_static_texture_distinguishes_sky_edges_and_occluders(self):
        image = np.full((64, 96, 3), [45, 55, 65], np.uint8)
        mask = np.ones((64, 96), np.uint8)
        mask[30:40, 3:7] = 0
        depth = np.full(mask.shape, 15., 'f')
        depth[:, 20:27] = 5.
        depth[:, 51:] = 0
        packed = static_textures.pack_view(image, mask, depth, (depth > 0).astype('f'))
        np.testing.assert_array_equal(packed['bgr'][32, 32], [65, 55, 45])
        self.assertEqual(packed['depth_mm'][32, 7], 0)
        self.assertEqual(packed['depth_mm'][32, 24], 5000)
        self.assertEqual(packed['confidence'][32, 24], 255)
        self.assertEqual(packed['confidence'][32, 27], 0)
        self.assertEqual(packed['depth_mm'][32, 55], 0)
        self.assertEqual(packed['depth_mm'][32, 72], 65535)

    def test_facades_detect_supported_vertical_extent_but_reject_ground(self):
        x, z = np.mgrid[-8:8:.15, .4:5:.15]
        points = np.column_stack((x.ravel(), np.full(x.size, 12.), z.ravel()))
        route = np.zeros((1, 3))
        walls = facade_texture.allocate(points, route)
        self.assertEqual(len(walls), 1)
        origin, normal, u, v, width, height = walls[0]
        self.assertAlmostEqual(origin[1], 12.)
        np.testing.assert_allclose(normal, [0, -1, 0], atol=1.e-6)
        self.assertAlmostEqual(np.dot(u, v), 0.)
        self.assertGreater(width*height, 100)
        self.assertEqual(facade_texture.allocate(points[:, [0, 2, 1]], route), [])

    def test_overhead_training_requires_visible_support_and_masks_actors(self):
        pts = np.tile([0., 0., 10.], (20, 1))
        k = np.array([[100., 0, 32], [0, 100., 32], [0, 0, 1]])
        mask = np.ones((32, 32), np.uint8)
        self.assertEqual(len(overhead_support(pts, k, np.eye(4), mask)[0]), 20)
        mask[16, 16] = 0
        self.assertIsNone(overhead_support(pts, k, np.eye(4), mask))
        self.assertIsNone(overhead_support(-pts, k, np.eye(4), 1-mask))

    def test_static_native_score_counts_holes_on_fixed_target_support(self):
        target = np.full((8, 8, 3), 80, np.uint8)
        pair = np.stack((target, target))
        pair[1, 2, 2] = 0
        depth = np.zeros((8, 8))
        depth[2:4, 2:4] = 3.
        mask = np.ones_like(depth, bool)
        mask[3, 3] = False
        stats = {}
        accumulate_static(stats, pair, target, mask, depth, depth*0)
        report = static_scores(stats)
        self.assertEqual(report['measured']['pixels'], 3)
        self.assertEqual(report['near_ground']['pixels'], 3)
        self.assertLess(report['measured']['candidate_db'], report['measured']['reference_db'])

    def test_vehicle_atlas_projection_uses_rigid_exposure_pose(self):
        pose = np.array([2., 3., 5., np.sqrt(.5), 0., 0., np.sqrt(.5)])
        camera = np.eye(4)
        camera[:3, 3] = [-1, -2, -1]
        local, eye = vehicle_textures.local_camera(camera, pose)
        np.testing.assert_allclose(local @ [1, 0, 0, 1], [1, 2, 4], atol=1.e-6)
        np.testing.assert_allclose(local @ np.r_[eye, 1], 0, atol=1.e-6)
        np.testing.assert_allclose(eye, [-1, 1, -4], atol=1.e-6)

    def test_vehicle_texture_rejects_mixed_visibility_and_foreground(self):
        alpha = np.ones((24, 24), np.float32)
        depth = alpha*10
        spread, other = alpha*0, alpha*0
        alpha[2, 2] = .35
        other[10, 10] = 5
        other[4, 19] = 14
        spread[19, 19] = 2
        weight = vehicle_textures.confidence(alpha, depth, spread, other)
        self.assertEqual(weight[3, 3], 0)
        self.assertEqual(weight[12, 10], 0)
        self.assertEqual(weight[4, 19], 1)
        self.assertEqual(weight[19, 19], 0)

    def test_vehicle_textures_limit_independent_views_per_actor(self):
        table = np.zeros((3, 7))
        table[:, 3] = 1
        def observation(i, actor, distance, count=20):
            v = np.eye(4)
            v[2, 3] = distance
            return (i, actor, None, np.diag([400, 400, 1]), v, np.arange(count), None, None, table, 0), None

        train = [observation(0, 1, 4), observation(1, 1, 4), observation(2, 1, 9),
                 observation(3, 1, 14, 8), observation(4, 2, 6)]
        selections = list(vehicle_textures.select_views(train, 3))
        self.assertEqual([item[0] for item, _ in selections], [0, 2, 4])
        self.assertEqual(len(list(vehicle_textures.select_views(train, 1))), 2)

    def test_body_panels_reject_sparse_tracks_and_ignore_isolated_spikes(self):
        rng = np.random.default_rng(810)
        geometry = np.ones((1500, 10), '<f4')
        geometry[:, :3] = rng.uniform(-1, 1, (len(geometry), 3))*[2.1, .9, .7]
        geometry[-1, :3] = 35
        planes = vehicle_textures.body_planes(geometry)
        self.assertGreater(len(planes), 6)
        self.assertLessEqual(len(planes), 256)
        np.testing.assert_allclose(np.linalg.norm(planes[:, :3], axis=1), 1., atol=1.e-6)
        self.assertLess(planes[:, 3].max(), 2.5)
        self.assertGreater(planes[:, 3].min(), .6)
        self.assertIsNone(vehicle_textures.body_planes(geometry[:250]))
        geometry[:, 0] *= 3
        self.assertIsNone(vehicle_textures.body_planes(geometry))

    def test_vehicle_display_clearance_edits_only_interior_static_opacity(self):
        xyz = [[.2, 0, .3], [0, 0, -1.7], [0, 0, 2], [2, 0, 0], [0, 0, 0]]
        model = SimpleNamespace(geom=np.ones((5, 10), '<f4'), ids=np.array([0, 0, 0, 0, 1], '<u4'),
                                times=np.array([100], '<u8'), poses=np.zeros((1, 2, 7), '<f4'),
                                layers=np.array([0, 1], 'u1'), sh=np.zeros((5, 4, 3), '<f4'),
                                header=struct.pack('<8s4I', b'RVGS0002', 5, 1, 2, 4))
        model.geom[:, :3] = xyz
        model.poses[:, :, 3] = 1
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)/'display.rvgs'
            self.assertEqual(vehicle_textures.clear_ego(model, np.zeros((1, 3)), target), 1)
            saved = Recording(target)
            np.testing.assert_array_equal(saved.geom[:, 9], [0, 1, 1, 1, 1])
            np.testing.assert_array_equal(saved.ids, model.ids)
            np.testing.assert_array_equal(saved.poses, model.poses)

    def test_vehicle_crop_preserves_projection_and_separates_other_returns(self):
        image = np.zeros((450, 800, 3), np.uint8)
        image[40, 785] = [1, 2, 3]
        k = np.array([[400., 0, 400], [0, 400, 225], [0, 0, 1]])
        item = (9, 4, 'sample.jpg', k, np.eye(4), np.array([785, 790]), np.array([40, 41]),
                np.array([8., 9.]), np.eye(7), 0)
        other = (np.array([784, 778, 640]), np.array([40, 38, 38]), np.array([8., 5., 6.]))
        with patch.object(cv2, 'imread', return_value=image):
            sample = refine_vehicles.crop(item, other)
        self.assertEqual(sample.measured.shape, (42, 35))
        np.testing.assert_array_equal(sample.image[20, 20], [3, 2, 1])
        np.testing.assert_array_equal(sample.k[:2, 2], [-365, 205])
        np.testing.assert_array_equal(k[:2, 2], [400, 225])
        self.assertEqual(sample.measured[20, 20], 8)
        self.assertEqual(np.count_nonzero(sample.context), 2)
        near, outside = refine_vehicles.masks(sample.measured, sample.context)
        self.assertTrue(near[20, 19])
        self.assertFalse(outside[20, 19])
        self.assertTrue(outside[18, 13])
        self.assertFalse(outside[18, 12])
        other_view = sample._replace(actor=6)
        small = sample._replace(measured=sample.measured*0)
        chosen = refine_vehicles.select_views([small, sample, other_view])
        self.assertEqual(list(chosen), [4, 6])
        self.assertIs(chosen[4][0], sample)

    def test_vehicle_render_only_trains_selected_instance_with_shared_visibility(self):
        # A static foreground, two vehicles and an absent track in the same frustum.
        data = torch.zeros(4, 14)
        data[:, 2] = torch.arange(3., 7.)
        data[:, 3] = 1
        cloud = SimpleNamespace(data=data, ids=torch.arange(4), offset=1)
        objects = np.zeros((4, 7), np.float32)
        objects[:3, 3] = 1
        sample = SimpleNamespace(actor=2, k=np.eye(3), view=np.eye(4), objects=objects, measured=np.ones((2, 2)))

        def composite(xyz, quat, scale, alpha, features, *args, **kwargs):
            self.assertEqual(len(xyz), 3)
            torch.testing.assert_close(features[:, 3], torch.tensor([0., 0., 1.]))
            weights = alpha*torch.cumprod(torch.cat([alpha.new_ones(1), 1-alpha[:-1]]), 0)
            values = weights @ torch.cat((features, xyz[:, 2:]), 1)
            return values.view(1, 1, 1, 5), None, None

        with patch.object(refine_vehicles, 'gpu', lambda a: torch.as_tensor(a, dtype=torch.float32)), \
                patch.object(refine_vehicles, 'spherical_harmonics', lambda d, v, sh: sh[:, 0]), \
                patch.object(refine_vehicles, 'rasterization', composite):
            rows, vehicle, _, opacity, _ = refine_vehicles.render_vehicle(
                SimpleNamespace(degree=0), cloud, sample, True)
        self.assertEqual(rows.tolist(), [2])
        self.assertAlmostEqual(opacity.item(), .125)
        opacity.sum().backward()
        self.assertGreater(vehicle.grad[0, 10].item(), 0)
        self.assertIsNone(data.grad)

    def test_geometry_neighbors_exclude_held_scans_repeats_and_other_lenses(self):
        frames = [dict(cameras=[dict(name=name, timestamp=stamp) for name, stamp in zip(('a', 'b'), stamps)])
                  for stamps in [(1, 1), (1, 2), (3, 3), (4, 4), (5, 5), (6, 6), (600007, 600007)]]
        items = groups(frames, 4)
        poses = np.zeros((7, 3, 4))
        poses[:, 0, 3] = np.arange(7)
        links = neighborhood(items, poses)
        self.assertEqual(links[0], ([2, 4], [4]))
        self.assertEqual(links[-1], ([], []))
        for (frame, name, _), (scans, views) in zip(items, links):
            self.assertNotIn(3, scans)
            self.assertNotIn(frame, scans)
            self.assertEqual(len(scans), len(set(scans)))
            self.assertTrue(all(items[j][1] == name and items[j][0] in scans for j in views))

    def test_geometry_consensus_needs_independent_scans_and_preserves_front_surface(self):
        xyz = torch.tensor([[25., 25., 10.], [50., 50., 20.], [-1., 20., 10.],
                            [25., 25., -10.], [95., 25., 10.]])
        other = torch.tensor([[35., 25., 10.]])
        buffers = zbuffers([xyz, other], torch.eye(3, 4), 6, 6)
        self.assertEqual((buffers < 60).sum(), 2)
        self.assertEqual(buffers[0, 2, 2], 10)
        measured = torch.zeros(6, 6)
        mask = torch.ones_like(measured)
        self.assertFalse(consensus(buffers[:1], measured, mask).any())
        self.assertEqual(consensus(buffers, measured, mask)[2, 2], 10)
        measured[1, 2] = 4
        torch.testing.assert_close(consensus(buffers, measured, mask), measured)
        measured[2, 2] = 5
        self.assertEqual(consensus(buffers, measured, mask)[2, 2], 5)
        self.assertFalse(consensus(buffers, measured, mask*0).any())
        buffers[1, 2, 3] = 16
        self.assertFalse(consensus(buffers, measured*0, mask).any())

    def test_geometry_reprojection_obeys_occlusion_and_depth_gradient(self):
        y, x = torch.meshgrid(torch.arange(6), torch.arange(12), indexing='ij')
        rays = torch.stack((x+.5, y+.5, torch.ones_like(x)), 2)
        reference = x.float()/12
        depth = torch.full_like(reference, 8., requires_grad=True)
        source = torch.stack((reference.roll(1, 1), torch.ones_like(reference), torch.full_like(reference, 64.)))
        projection = torch.eye(3, 4)
        projection[0, 3] = 10
        valid = x < 9

        def loss(z):
            return warp_loss(z, rays, source, projection, reference, valid)

        self.assertAlmostEqual(float(loss(depth.detach()+2)), 0., places=6)
        loss(depth).backward()
        self.assertLess(float(depth.grad.sum()), 0)
        source[2].fill_(4)
        self.assertEqual(float(loss(depth.detach())), 0)
        source[2].fill_(64)
        source[1].zero_()
        self.assertEqual(float(loss(depth.detach())), 0)

    def test_texture_alignment_recovers_subpixel_shift_only_with_support(self):
        k = np.array([[300., 0, 80], [0, 300., 60], [0, 0, 1]])
        rgb = np.random.default_rng(9).random((120, 160, 3), dtype=np.float32)
        image = cv2.warpAffine(rgb, np.float32([[1, 0, .5], [0, 1, 0]]), (160, 120))
        valid = np.ones(rgb.shape[:2], np.float32)
        view = np.eye(4)
        corrected, delta = align(k, view, rgb, valid*8, valid, image, valid)
        self.assertAlmostEqual(300*(delta[0]/8+delta[4]), .5, delta=.2)
        self.assertTrue((abs(delta[:3]) <= .035).all())
        self.assertTrue((abs(delta[3:]) <= .003).all())
        np.testing.assert_allclose(corrected[:3, 3], delta[:3])
        for mask, target in [(valid*0, image), (valid, image*0), (valid, rgb)]:
            unchanged, delta = align(k, view, rgb, valid*8, valid, target, mask)
            np.testing.assert_array_equal(unchanged, view)
            np.testing.assert_array_equal(delta, 0)

    def test_texture_rejects_occlusions_and_repeated_holdout_exposures(self):
        alpha = torch.ones(32, 32)
        depth = alpha*8
        depth[:, 16:] = 14
        mask, measured = alpha.clone(), alpha*0
        mask[6, 6] = 0
        measured[24, 24] = 4
        valid = visibility(alpha, depth, mask, measured)
        self.assertEqual(valid[24, 6], 1)
        self.assertEqual(valid[6, 8], 0)
        self.assertEqual(valid[24, 23], 0)
        self.assertEqual(valid[15, 13], 0)
        frames = [dict(cameras=[dict(name=name, timestamp=t, image=name+str(t))
                                for name, t in zip(('a', 'b'), times)])
                  for times in [(1, 1), (1, 2), (3, 2)]]
        self.assertEqual(training_paths(Path('.'), frames, 2), [Path('b1'), Path('a3')])

    def test_optional_stereo_respects_route_height_and_can_leave_dense_map_unchanged(self):
        route = np.array([[0., 0., 1.], [0., 5., 2.]])
        rows = np.zeros((12, 8), 'f')
        rows[:2, :3] = [[2., 0., 3.], [6., 5., 3.]]
        distance, height = corridor(rows[:2], route)
        np.testing.assert_allclose(distance, [2., 6.])
        np.testing.assert_allclose(height, [2., 1.])
        for batch in (rows[:0], rows):
            self.assertEqual(fuse(batch, rows[:, :3], 12, allow_empty=True).shape, (0, 8))
            with self.assertRaises(ValueError):
                fuse(batch, rows[:, :3], 12)

    def test_stereo_baselines_and_independent_depth_agreement(self):
        eyes = np.zeros((8, 3))
        eyes[:, 0] = [-5, -2.6, -1, 0, .1, .95, 2.62, 5]
        self.assertEqual(neighbors(eyes, 3), [2, 1, 5, 6])
        depth = np.full((2, 2), 10.)
        xyz = np.array([[5, 5, 10], [5, 5, 13], [-.01, 0, 10], [2, 3, -1]])
        hits = consistent([np.eye(3, 4)]*2, [depth, depth+.1], xyz)
        np.testing.assert_array_equal(hits, [2, 0, 0, 0])

    def test_stereo_depth_disallows_flat_ambiguous_and_boundary_matches(self):
        inv = torch.linspace(.05, .15, 11)
        curve = ((inv-.09)*10)**2
        cost = torch.stack((curve, curve*0, curve, curve.flip(0)), dim=1)[:, None, :]
        cost[9, 0, 2] = 0
        cost[0, 0, 3] = -.01
        depth = select_depth(cost, inv)
        np.testing.assert_allclose(depth, [[1/.09, 0., 0., 0.]], rtol=1.e-5)

    def test_stereo_plane_sweep_recovers_known_parallax(self):
        k = torch.diag(torch.tensor([40., 40., 1.]))
        rays = torch.tensor(camera_rays(k.numpy(), np.eye(4), 12, 40), dtype=torch.float32)
        ref = torch.rand((3, 12, 40), generator=torch.Generator().manual_seed(42))
        ref[2] = 1
        sources = []
        for shift in (-4, 4):
            view = torch.eye(4)
            view[0, 3] = shift/4
            sources.append((k, view, ref.roll(shift, 2)))
        inv = torch.linspace(.05, .15, 21)
        depth = sweep(ref, sources, inv, rays, torch.zeros(3))
        np.testing.assert_allclose(depth[:, 10:30].median().item(), 10., atol=.1)
        ref[2] = 0
        self.assertFalse(sweep(ref, sources, inv, rays, torch.zeros(3)).any())

    def test_stereo_insertion_keeps_previous_geometry_and_instance_ids(self):
        model = SimpleNamespace(ids=np.array([0, 3], dtype='<u4'),
                                geom=np.ones((2, 10), np.float32), sh=np.ones((2, 9, 3), np.float32))
        points = np.zeros((16, 8), np.float32)
        points[:, :2] = np.indices((4, 4)).reshape(2, -1).T*.2
        points[:, 7] = 2
        self.assertEqual(add_layer(model, points), 1)
        np.testing.assert_array_equal(model.ids, [0]*17+[3])
        np.testing.assert_array_equal(model.geom[[0, -1]], np.ones((2, 10)))
        np.testing.assert_array_equal(model.sh[[0, -1]], np.ones((2, 9, 3)))
        self.assertTrue((model.geom[1:-1, 8] < model.geom[1:-1, 3]).all())

    def test_background_projection_wraps_and_respects_camera_origin(self):
        rays = np.array([[-1., 1.e-8, 0], [-1., -1.e-8, 0], [0., 0., -1.]])
        bins, valid = shell_bins(rays, np.zeros(3), 180)
        np.testing.assert_array_equal(valid, [True, True, False])
        np.testing.assert_array_equal(bins % WIDTH, [WIDTH-1, 0])
        translated, _ = shell_bins(rays, np.array([0, 10., 0]), 180)
        self.assertNotEqual(translated[0], bins[0])
        acc = np.zeros((HEIGHT*WIDTH, 4), np.float32)
        acc[bins[0]] = [0., 4., 2., 4.]
        rgb, mask = shell_colors(acc)
        self.assertTrue(mask[bins[1]])
        np.testing.assert_allclose(rgb[bins[1]], [0., 1., .5])
        self.assertFalse(mask[bins[1]+WIDTH//2])

    def test_surface_input_must_have_stored_rgb_and_exact_length(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'surface.ply'
            data = np.zeros(3, SURFACE)
            data['observations'] = 1
            data['rgb_valid'] = [1, 0, 1]
            with path.open('wb') as f:
                write_ply_header(f, 3, 'property uchar label\nproperty float intensity\n'
                                       'property uint observations\nproperty uchar rgb_valid\n')
                data.tofile(f)
            np.testing.assert_array_equal(read_surface(path), data)
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                read_surface(path)

    def test_surface_seeds_exclude_unsupported_repeated_and_gray_points(self):
        points = np.zeros(5, SURFACE)
        points['xyz'][:, 0] = [0, .1, .2, .3, .8]
        points['rgb_valid'] = [1, 0, 1, 1, 1]
        background = np.zeros((1, 3))
        samples = points['xyz'][:4]
        chosen, d = select_points(points, background, samples, 10)
        np.testing.assert_allclose(d, [.2, .3])
        np.testing.assert_allclose(chosen['xyz'][:, 0], [.2, .3])
        with self.assertRaises(ValueError):
            select_points(points, background+5, samples, 10)

    def test_surface_planes_preserve_actor_suffix_and_color_channels(self):
        model = SimpleNamespace(ids=np.array([0, 1], dtype='<u4'),
                                geom=np.ones((2, 10), np.float32), sh=np.ones((2, 9, 3), np.float32))
        points = np.zeros(16, SURFACE)
        points['xyz'][:, :2] = np.indices((4, 4)).reshape(2, -1).T*.1
        points['rgb'] = [255, 64, 0]
        augment(model, points, np.full(16, .1))
        np.testing.assert_array_equal(model.ids, [0]*17+[1])
        np.testing.assert_allclose(model.geom[[0, -1]], 1)
        np.testing.assert_allclose(model.sh[[0, -1]], 1)
        np.testing.assert_allclose(model.sh[1, 0]*.28209479+.5, [1, 64/255, 0], atol=1.e-6)
        self.assertTrue((model.geom[1:-1, 8] < model.geom[1:-1, 3]).all())
        self.assertTrue((model.geom[1:-1, 8] > 0).all())

    def test_smpl_local_rotations_propagate_from_parent_pivots(self):
        joints = np.zeros((24, 3))
        joints[:, 0] = np.arange(1, 25)
        parents = np.arange(-1, 23)
        angles = np.zeros((2, 24, 3))
        angles[1, :2, 2] = np.pi/2
        frames = joint_transforms(joints, parents, angles)
        np.testing.assert_allclose(frames[0], np.tile(np.eye(3, 4), (24, 1, 1)))
        # Root remains at (1, 0), child moves to (1, 1), grandchild to (0, 1).
        np.testing.assert_allclose(frames[1, 2] @ [3., 0., 0., 1.], [0., 1., 0.], atol=1.e-8)
        parents[4] = 5
        with self.assertRaises(ValueError):
            joint_transforms(joints, parents, angles)

    def test_smpl_blends_local_transforms_and_rejects_bad_weights(self):
        points = np.array([[0., 1., 2.], [0., 1., 0.]])
        weights = np.zeros((2, 24))
        weights[:, :2] = [[.25, .75], [1, 0]]
        frames = np.tile(np.eye(3, 4), (2, 24, 1, 1))
        frames[1, 1, 0, 3] = .2
        delta = skin(points, points, weights, frames)
        np.testing.assert_allclose(delta[1, :, 0], [.15, 0])
        np.testing.assert_allclose(delta[0], 0)
        with self.assertRaises(ValueError):
            skin(points, points, weights*.4, frames)

    def test_deformation_locality_and_missing_evidence(self):
        angles = np.zeros((2, 4))
        angles[0, 0] = .4
        offsets = limbs(np.array([[0., .1, -.6], [0., -.1, -.6], [0., 0., .7]]), angles)
        self.assertGreater(np.linalg.norm(offsets[0]), .05)
        np.testing.assert_allclose(offsets[1:], 0)
        values = interpolate([0, 100000000, 800000000], [(0, np.ones(3)), (200000000, np.zeros(3))], limit_ms=200)
        np.testing.assert_allclose(values[:, 0], [1, .5, 0])

    def test_environment_rejects_downward_rays_and_limits_color_gains(self):
        k = np.array([[2., 0, 1], [0, 2, 1], [0, 0, 1]])
        view = np.eye(4)
        view[:3, :3] = [[0, -1, 0], [0, 0, -1], [1, 0, 0]]
        slots, valid = directions(k, view, 2, 2)
        self.assertTrue(valid[0].all())
        self.assertFalse(valid[1].any())
        samples = [(0, 0, slots[valid], np.full((2, 3), .5), np.ones(2))]
        maps, gains = fit(samples, 2)
        self.assertTrue((maps[0, slots[valid], 3] > 0).all())
        self.assertFalse(maps[1].any())
        self.assertTrue(((gains >= .88) & (gains <= 1.12)).all())

    def test_layer_ids_include_static_and_reject_mismatched_recordings(self):
        self.assertEqual(actor_layer('human.pedestrian.adult'), 'pedestrian')
        self.assertEqual(actor_layer('vehicle.bicycle'), 'rider')
        self.assertEqual(actor_layer('vehicle.car'), 'vehicle')
        capture = dict(scene='one', frames=[dict(lidar_timestamp=1)])
        meta = dict(version=1, scene='one', lidar_us=[1], actors=[dict(id=2, layer='rider')])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path/'offline_layers.json').write_text(json.dumps(meta))
            self.assertEqual(load_layers(path, capture, [[[1]]], 3).tolist(), [0, 4, 3])
            with self.assertRaises(ValueError):
                load_layers(path, capture, [[[0]]], 3)
            with self.assertRaises(ValueError):
                load_layers(path, dict(capture, scene='two'), [[[1]]], 3)

    def test_exposure_interpolation_wrap_and_absence(self):
        t = np.array([0, 100000000], dtype=np.uint64)
        yaw = np.deg2rad([179., -179.])
        poses = np.zeros((2, 3, 5))
        poses[:, 0, 3] = 1
        poses[:, 1, 3:] = np.stack((np.cos(yaw), np.sin(yaw)), axis=1)
        poses[1, 1, 0] = 2
        poses[1, 2, 3] = 1
        poses = quaternion_poses(poses)
        mid = exposure_pose(t, poses, 0, 50000)
        np.testing.assert_array_equal(mid[2], 0)
        xyz = np.array([[1., 1, 0], [1., 0, 0]], dtype=np.float32)
        moved = move_returns(xyz, np.array([0, 1]), mid)
        np.testing.assert_allclose(moved, [[1, 1, 0], [0, 0, 0]], atol=1e-6)
        actual, _ = place(torch.from_numpy(xyz), torch.zeros(2, 4), torch.from_numpy(mid[:2]))
        np.testing.assert_allclose(actual.numpy(), moved, atol=1e-6)
        np.testing.assert_array_equal(exposure_pose([0, 300000000], poses, 0, 50000), poses[0])

    def test_static_exclusions_apply_to_repeated_exposures_and_plane_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene = Path(tmp)
            (scene/'pointcloud').mkdir()
            frames = []
            poses = []
            for i in range(2):
                cams = [dict(name=str(k), timestamp=0 if k == 0 else i, image='stub',
                             projection=np.eye(3, 4).flatten().tolist()) for k in range(6)]
                frames.append(dict(frame_id=i, cameras=cams))
                poses.append([i, *np.eye(3, 4).flatten()])
                np.array([1, 1, 5, 1], np.float32).tofile(scene/f'pointcloud/{i:06d}.bin')
            (scene/'cameras.json').write_text(json.dumps(dict(frames=frames)))
            (scene/'offline_boxes.json').write_text('[[], []]')
            np.savetxt(scene/'poses.csv', poses)
            with patch('tools.reconstruction.dataset.cv2.imread', return_value=np.zeros((225, 400, 3), np.uint8)):
                correction = np.eye(4)
                correction[0, 3] = .02
                table = {(str(k), 0): correction for k in range(1, 6)}
                samples, train, held = observations(scene, 4, 2, 2, exclude_repeats=True, registration=table)
            self.assertEqual((len(samples), len(train), len(held)), (5, 5, 6))
            self.assertAlmostEqual(train[0][1][0, 3], .02)
            self.assertAlmostEqual(held[0][1][0, 3], 0.)

    def test_static_plane_rejects_lines_and_distant_surfaces(self):
        xy = np.mgrid[-3:4, -3:4].reshape(2, -1).T*.08
        plane = np.column_stack((xy, np.ones(len(xy))))
        line = np.column_stack((np.arange(-10, 11)*.06, np.full(21, 3), np.ones(21)))
        xyz = np.array([[0, 0, .95], [0, 3, 1], [0, 0, 2.]])
        anchors = plane_anchors(xyz, np.vstack((plane, line)))
        np.testing.assert_allclose(anchors[0, :3]*anchors[0, 3], [0, 0, .05], atol=1e-6)
        np.testing.assert_array_equal(anchors[1:], 0)

    def test_static_loss_ignores_mask_boundaries_and_constant_offsets(self):
        residual = torch.ones(5, 5, 3)
        residual[:, 2] = 0
        mask = torch.ones(5, 5)
        self.assertGreater(float(gradient_loss(residual, mask)), 0.)
        mask[:, 2] = 0
        self.assertEqual(float(gradient_loss(residual, mask)), 0.)
        self.assertEqual(float(gradient_loss(residual, mask*0)), 0.)

    def test_static_frustum_culls_behind_and_outside(self):
        xyz = torch.tensor([[1., 1., 5.], [0., 0., -1.], [0., 0., 70.], [80., 1., 1.]])
        indices = frustum(xyz, torch.eye(3), torch.eye(4), 20, 20)
        self.assertEqual(indices.tolist(), [0])

    @patch('tools.reconstruction.quality.gpu', lambda a: torch.as_tensor(a, dtype=torch.float32))
    def test_actor_split_and_save_preserve_background_and_track_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, dest = Path(tmp)/'old.rvgs', Path(tmp)/'new.rvgs'
            ids = [0, 1, 1, 1, 1, 1, 2]
            poses = np.arange(15, dtype='<f4')
            geom = np.arange(70, dtype='<f4').reshape(7, 10)
            sh = np.arange(84, dtype='<f4').reshape(7, 4, 3)
            source.write_bytes(struct.pack('<8s4IQ7I', b'RVGS0001', 7, 1, 3, 4, 123, *ids) +
                               poses.tobytes()+geom.tobytes()+sh.tobytes())
            model = Recording(source)
            data = torch.zeros(7, 23)
            data[:, 3] = 1
            data[:, 7:10] = np.log(.1)
            cloud = Cloud(data, torch.zeros(7, 6), torch.tensor(ids))
            cloud.count[1] = 4
            cloud.importance[1] = 1
            self.assertEqual(model.densify(cloud), 1)
            self.assertEqual(model.save(dest, cloud), 2)
            saved = Recording(dest)
            np.testing.assert_array_equal(saved.times, [123])
            np.testing.assert_array_equal(saved.poses.flatten(), poses)
            np.testing.assert_array_equal(saved.ids, [0, 1, 1, 1, 1, 1, 1, 2])
            np.testing.assert_array_equal(saved.geom[[0, -1]], geom[[0, -1]])
            np.testing.assert_array_equal(saved.sh[[0, -1]], sh[[0, -1]])
            np.testing.assert_allclose(saved.geom[[1, 6], 2], [-.045, .045])
            with self.assertRaises(FileExistsError):
                model.save(dest, cloud)
            cloud.count[0] = 1
            with self.assertRaises(ValueError):
                model.save(Path(tmp)/'invalid.rvgs', cloud)
            with self.assertRaises(ValueError):
                model.save(Path(tmp)/'mixed.rvgs', cloud, static=True)
            cloud.count[1:] = 0
            actor_geom = model.geom[1:].copy()
            actor_sh = model.sh[1:].copy()
            static_path = Path(tmp)/'static.rvgs'
            self.assertEqual(model.save(static_path, cloud, static=True), 1)
            static = Recording(static_path)
            np.testing.assert_array_equal(static.geom[1:], actor_geom)
            np.testing.assert_array_equal(static.sh[1:], actor_sh)

    @patch('tools.reconstruction.quality.gpu', lambda a: torch.as_tensor(a, dtype=torch.float32))
    def test_static_budget_keeps_actor_suffix_and_plane_reference(self):
        model = Recording.__new__(Recording)
        model.ids = np.array([0]*16+[1, 2])
        model.geom = np.arange(18)
        model.sh = np.arange(18)
        data = torch.zeros(18, 23)
        data[:, 3] = 1
        data[:, 7:10] = np.log(.1)
        data[2, 10] = -10
        cloud = Cloud(data, torch.zeros(18, 6), torch.tensor(model.ids))
        cloud.count[:16] = 6
        cloud.importance[3:5] = torch.tensor([10., 4.])
        planes = torch.tensor([[0., 0., 1., .03]]*16)
        with self.assertRaises(ValueError):
            adapt_static(model, cloud, planes, 15)
        planes, stats = adapt_static(model, cloud, planes, 16)
        self.assertEqual(stats, dict(split=1, pruned=1, final_static=16))
        self.assertEqual(cloud.offset, 16)
        self.assertEqual(model.geom[-2:].tolist(), [16, 17])
        self.assertNotIn(2, model.geom)
        self.assertEqual(list(model.geom).count(3), 2)
        torch.testing.assert_close(planes[:, 3]+cloud.prior[:16, 2], torch.full((16,), .03))

    def test_full_image_score_counts_missing_regions(self):
        frame = np.full((24, 32, 3), .5, np.float32)
        self.assertAlmostEqual(luma_ssim(frame, frame), 1, places=5)
        missing = frame.copy()
        missing[:, :16] = 0
        self.assertLess(luma_ssim(frame, missing), .6)

    def test_rigid_correction_excludes_people_and_absent_vehicles(self):
        times = [0, 100000000, 200000000]
        track = Trajectory(times, 3, device='cpu')
        poses = np.zeros((3, 3, 5), dtype=np.float32)
        poses[:, :, 3] = 1
        poses[2, 1, 3] = 0
        reference = quaternion_poses(poses)
        with torch.no_grad():
            track.raw.fill_(.5)
        adjusted, penalty = track.at(torch.tensor(reference[0, 1]), 1, times[0])
        (adjusted.sum()+penalty).backward()
        self.assertTrue(torch.isfinite(track.raw.grad).all())
        self.assertGreater(float(track.raw.grad[1].abs().sum()), 0)
        result, stats = track.bake(poses, np.array([0, 1, 2]))
        self.assertEqual(stats['corrected'], 2)
        self.assertGreater(result[0, 1, 4], 0)
        np.testing.assert_array_equal(result[:, [0, 2]], reference[:, [0, 2]])
        np.testing.assert_array_equal(result[2, 1], 0)
        np.testing.assert_allclose(np.linalg.norm(result[:2, 1, 3:], axis=1), 1, atol=1e-6)

    @patch('tools.reconstruction.quality.gpu', lambda a: torch.as_tensor(a, dtype=torch.float32))
    def test_rvgs_v2_round_trip_and_invalid_pose(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'v2.rvgs'
            header = struct.pack('<8s4IQ2I3B', b'RVGS0002', 2, 1, 3, 4, 111, 0, 1, 0, 1, 2)
            poses = np.array([[0, 0, 0, 1, 0, 0, 0], [1, 2, 3, .8, .6, 0, 0], [0]*7], '<f4')
            body = np.zeros((2, 22), '<f4').tobytes()
            path.write_bytes(header+poses.tobytes()+body)
            model = Recording(path)
            data = torch.zeros(2, 23)
            data[:, 3] = 1
            cloud = Cloud(data, torch.zeros(2, 6), torch.tensor([0, 1]))
            cloud.count[1] = 1
            dst = path.with_name('new.rvgs')
            model.save(dst, cloud)
            saved = Recording(dst)
            np.testing.assert_array_equal(saved.poses[0], poses)
            np.testing.assert_array_equal(saved.layers, [0, 1, 2])
            poses[1, 3] = .1
            path.write_bytes(header+poses.tobytes()+body)
            with self.assertRaises(ValueError):
                Recording(path)

    def test_native_scene_export_preserves_rotation_and_ids(self):
        model = {'xyz': torch.tensor([[1., 2., 3.]]), 'ids': torch.tensor([0]), 'timestamps_ns': [111],
                 'replay': torch.tensor([[[0., 0., 0., 1., 0.]]]), 'quat': torch.tensor([[1., 0., 0., 1.]]),
                 'log_scale': torch.log(torch.tensor([[1., 2., 3.]])), 'opacity': torch.zeros(1),
                 'dc': torch.zeros(1, 3), 'sh': torch.zeros(1, 8, 3)}
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/'model.pt'
            dest = Path(tmp)/'scene.rvgs'
            torch.save(model, source)
            export(source, dest)
            data = dest.read_bytes()
            header = struct.unpack_from('<8s4IQI', data)
            self.assertEqual(header, (b'RVGS0001', 1, 1, 1, 9, 111, 0))
            geom = struct.unpack_from('<10f', data, 36+20)
            np.testing.assert_allclose(geom, [1, 2, 3, 4, 0, 0, 1, 0, 9, .5], atol=1e-5)
            self.assertEqual(len(data), 36+20+40+108)
            with self.assertRaises(FileExistsError):
                export(source, dest)
            model['ids'][0] = 1
            torch.save(model, source)
            with self.assertRaises(ValueError):
                export(source, Path(tmp)/'bad.rvgs')

    @patch('tools.reconstruction.compare_quality.frame_model', lambda model: model)
    def test_edge_score_uses_measured_photo_edges_for_both_models(self):
        photo = np.zeros((4, 6, 3), np.uint8)
        photo[:, 3:] = 255
        depth = torch.zeros(4, 6)
        depth[1, 1:4] = 5
        mask = torch.ones_like(depth)
        mask[1, 3] = 0
        alpha = torch.ones_like(depth)
        error = torch.zeros(4, 6, 3)
        error[1, 1] = 1
        error[1, 2] = .1
        views = [(None, None, photo, mask, depth)]
        predicted = depth.clone()
        predicted[1, 2] += 2
        predicted[1, 3] += 3  # masked return
        results = [(error, predicted, alpha, depth, mask), (error/2, depth, alpha, depth, mask)]
        with patch('tools.reconstruction.compare_quality.evaluate_view', side_effect=results):
            scores = paired([{'ids': 0}, {'ids': 0}], views)
        self.assertEqual((scores['measured'], scores['edges']), (2, 1))
        self.assertAlmostEqual(scores['reference']['edge_psnr_db'], 20, places=5)
        self.assertAlmostEqual(scores['candidate']['edge_psnr_db'], 26.0206, places=5)
        self.assertEqual(scores['common_edges'], 1)
        self.assertEqual(scores['reference']['common_edge_depth_mae_m'], 2)
        self.assertEqual(scores['reference']['common_depth_over_1m_fraction'], .5)
        self.assertEqual(scores['candidate']['common_depth_over_1m_fraction'], 0)

    @patch('tools.reconstruction.quality.gpu', lambda a: torch.as_tensor(a, dtype=torch.float32))
    def test_native_frame_keeps_edges_and_nearest_depth(self):
        capture = Capture.__new__(Capture)
        capture.images = np.zeros((1, 900, 1600, 3), np.uint8)
        capture.images[0, -1, -1, 1] = 255
        capture.views = torch.eye(4)[None]
        capture.intrinsics = np.array([[[1200., 0., 800.], [0., 1150., 450.], [0., 0., 1.]]])
        capture.points = [np.array([[1599, 899, 7], [1599, 899, 4], [0, 0, 9],
                                    [1600, 0, 5], [22, 900, 2]], dtype='f')]
        rng = np.random.default_rng(42)
        k, image, depth = capture.sample(0, 1, rng, full=True)
        np.testing.assert_array_equal(k.numpy(), capture.intrinsics[0])
        self.assertEqual(image.shape, (900, 1600, 3))
        self.assertEqual(float(image[-1, -1, 1]), 1)
        self.assertEqual(int(depth.count_nonzero()), 2)
        self.assertEqual(float(depth[-1, -1]), 4)
        self.assertEqual(float(depth[0, 0]), 9)
        k, image, depth = capture.sample(0, 2, rng)
        self.assertEqual(image.shape, (450, 800, 3))
        self.assertEqual(float(k[0, 0]), 600)
        self.assertEqual(float(depth[-1, -1]), 4)
        with self.assertRaises(ValueError):
            capture.sample(0, 2, rng, full=True)

    def test_native_frustum_includes_bottom_right(self):
        data = torch.zeros(2, 38)
        data[:, :3] = torch.tensor([[7., 4., 10.], [10., 8., 10.]])
        ids = torch.zeros(2, dtype=torch.long)
        table = torch.tensor([[0., 0., 0., 1., 0.]])
        lens = torch.tensor([[1000., 0, 800], [0, 1000, 450], [0, 0, 1]])
        args = (data, ids, table, torch.eye(4), lens, 2)
        self.assertEqual(visible(*args, 1600, 900).tolist(), [0])
        self.assertEqual(visible(*args, 800, 450).tolist(), [])

    def test_pose_is_bounded_and_differentiable(self):
        raw = torch.zeros(6, requires_grad=True)
        pose = corrected(torch.eye(4), raw)
        torch.testing.assert_close(pose, torch.eye(4))
        (pose[0, 1]+pose[1, 3]).backward()
        self.assertLess(float(raw.grad[5]), 0)
        self.assertGreater(float(raw.grad[1]), 0)
        pose = corrected(torch.eye(4), torch.full((6,), 100.))
        self.assertLessEqual(float(pose[:3, 3].abs().max()), .04)
        torch.testing.assert_close(pose[:3, :3].T @ pose[:3, :3], torch.eye(3))

    def test_actor_snapshot_and_frustum_do_not_mutate_model(self):
        ids = torch.tensor([0, 1, 2])
        # Second actor is absent. First actor is rotated by 90 degrees.
        table = torch.tensor([[0., 0, 0, 1, 0], [2., 1, 10, 0, 1], [0., 0, 0, 0, 0]])
        data = torch.zeros(3, 38)
        data[:, :3] = torch.tensor([[0., 0, 10], [1., 0, 0], [0., 0, 5]])
        data[:, 3] = 1
        original = data.clone()
        lens = torch.tensor([[400., 0, 400], [0, 400, 225], [0, 0, 1]])
        idx = visible(data, ids, table, torch.eye(4), lens, 1)
        self.assertEqual(idx.tolist(), [0, 1])
        p = {'xyz': data[:, :3], 'quat': data[:, 3:7], 'log_scale': data[:, 7:10],
             'opacity': data[:, 10], 'dc': data[:, 11:14], 'sh': data[:, 14:].view(3, 8, 3),
             'ids': ids, 'replay': table[None]}
        self.assertEqual(len(frame_model(p)['xyz']), 1)
        frame = frame_model(p, 0)
        torch.testing.assert_close(frame['xyz'], torch.tensor([[0., 0, 10], [2., 2, 10]]))
        torch.testing.assert_close(frame['quat'][1], torch.tensor([.5**.5, 0, 0, .5**.5]))
        torch.testing.assert_close(original, data)


if __name__ == '__main__':
    unittest.main()
