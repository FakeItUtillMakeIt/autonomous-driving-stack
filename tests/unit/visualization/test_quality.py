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
    from tools.reconstruction.compare_quality import luma_ssim, paired
    from tools.reconstruction.dataset import observations
    from tools.reconstruction.export_native import export
    from tools.reconstruction.multiview import (add_layer, camera_rays, consistent, neighbors,
                                                 select_depth, sweep)
    from tools.reconstruction.quality import Capture, Cloud, corrected, visible
    from tools.reconstruction.refine_actors import Recording, Trajectory
    from tools.reconstruction.refine_static import adapt_static, frustum, gradient_loss, plane_anchors
    from tools.reconstruction.refine_surface import SURFACE, augment, read_surface, select_points
    from tools.reconstruction.refine_texture import align, training_paths, visibility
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
                samples, train, held = observations(scene, 4, 2, 2, exclude_repeats=True)
            self.assertEqual((len(samples), len(train), len(held)), (5, 5, 6))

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
        results = [(err, depth, alpha, depth, mask) for err in (error, error/2)]
        with patch('tools.reconstruction.compare_quality.evaluate_view', side_effect=results):
            scores = paired([{'ids': 0}, {'ids': 0}], views)
        self.assertEqual((scores['measured'], scores['edges']), (2, 1))
        self.assertAlmostEqual(scores['reference']['edge_psnr_db'], 20, places=5)
        self.assertAlmostEqual(scores['candidate']['edge_psnr_db'], 26.0206, places=5)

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
